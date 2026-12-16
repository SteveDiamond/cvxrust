/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Curvature tracking for DCP (Disciplined Convex Programming).
//!
//! This module implements the curvature rules that determine whether an
//! expression is convex, concave, affine, or unknown.

use crate::dcp::sign::Sign;
#[cfg(test)]
use crate::expr::Array;
use crate::expr::eval::evaluate_for_canonicalization;
use crate::expr::power::PowerKind;
use crate::expr::semidefinite::{self, Definiteness};
use crate::expr::{Expr, ExprKind};

/// Curvature of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Curvature {
    /// Constant value (most restrictive).
    Constant,
    /// Affine function (both convex and concave).
    Affine,
    /// Convex function.
    Convex,
    /// Concave function.
    Concave,
    /// Unknown curvature (not DCP-compliant).
    Unknown,
}

impl Curvature {
    /// Check if the curvature is convex (constant, affine, or convex).
    pub fn is_convex(self) -> bool {
        matches!(
            self,
            Curvature::Constant | Curvature::Affine | Curvature::Convex
        )
    }

    /// Check if the curvature is concave (constant, affine, or concave).
    pub fn is_concave(self) -> bool {
        matches!(
            self,
            Curvature::Constant | Curvature::Affine | Curvature::Concave
        )
    }

    /// Check if the curvature is affine (constant or affine).
    pub fn is_affine(self) -> bool {
        matches!(self, Curvature::Constant | Curvature::Affine)
    }

    /// Check if this is a constant.
    pub fn is_constant(self) -> bool {
        matches!(self, Curvature::Constant)
    }

    /// Negate the curvature (convex <-> concave).
    pub fn negate(self) -> Self {
        match self {
            Curvature::Convex => Curvature::Concave,
            Curvature::Concave => Curvature::Convex,
            other => other,
        }
    }
}

/// Combine curvatures for addition: `a + b`.
pub fn add_curvature(a: Curvature, b: Curvature) -> Curvature {
    use Curvature::*;
    match (a, b) {
        // Constants don't affect curvature
        (Constant, x) | (x, Constant) => x,
        // Affine + Affine = Affine
        (Affine, Affine) => Affine,
        // Affine doesn't affect non-constant curvature
        (Affine, x) | (x, Affine) => x,
        // Convex + Convex = Convex
        (Convex, Convex) => Convex,
        // Concave + Concave = Concave
        (Concave, Concave) => Concave,
        // Convex + Concave = Unknown
        (Convex, Concave) | (Concave, Convex) => Unknown,
        // Unknown propagates
        (Unknown, _) | (_, Unknown) => Unknown,
    }
}

/// Determine if a matrix is PSD, NSD, or neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(test)]
pub(crate) enum PsdStatus {
    Psd,     // Positive semi-definite
    Nsd,     // Negative semi-definite
    Neither, // Indefinite or non-symmetric
}

#[cfg(test)]
impl PsdStatus {
    /// Determine PSD status of an array.
    pub fn of_array(arr: &Array) -> Self {
        match semidefinite::analyze(arr).map(|analysis| analysis.kind) {
            Some(Definiteness::Zero | Definiteness::Psd) => PsdStatus::Psd,
            Some(Definiteness::Nsd) => PsdStatus::Nsd,
            _ => PsdStatus::Neither,
        }
    }
}

impl Expr {
    /// Get the curvature of this expression.
    pub fn curvature(&self) -> Curvature {
        // A sparse reduction that overflows is still constant. Indexing may
        // discard it before the compiled coefficients are checked.
        if evaluate_for_canonicalization(self).is_some() {
            return Curvature::Constant;
        }
        match self.kind() {
            // Leaves
            ExprKind::Variable(_) => Curvature::Affine,
            ExprKind::Constant(_) => Curvature::Constant,

            // Affine operations preserve/combine curvatures
            ExprKind::Add(a, b) => add_curvature(a.curvature(), b.curvature()),
            ExprKind::Neg(a) => a.curvature().negate(),
            // A scalar reduction can hide an incompatible product's dimensions.
            ExprKind::MatMul(..) if self.validate_result_storage().is_err() => Curvature::Unknown,
            ExprKind::Mul(a, b) | ExprKind::MatMul(a, b) => mul_curvature(a, b),
            ExprKind::Promote(a, _) => a.curvature(),
            ExprKind::Sum(a, _) => a.curvature(),
            ExprKind::Reshape(a, _) => a.curvature(),
            ExprKind::Index(a, _) => a.curvature(),
            ExprKind::VStack(exprs) => combine_all_curvatures(exprs),
            ExprKind::HStack(exprs) => combine_all_curvatures(exprs),
            ExprKind::Transpose(a) => a.curvature(),
            ExprKind::Trace(a) => a.curvature(),

            // Nonlinear convex atoms
            ExprKind::NormInf(x) => {
                // max_i |x_i| is increasing on nonnegative arguments and
                // decreasing on nonpositive arguments.
                let curvature = x.curvature();
                if curvature.is_affine()
                    || (curvature.is_convex() && x.is_nonneg())
                    || (curvature.is_concave() && x.is_nonpos())
                {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Norm1(x) | ExprKind::Norm2(x) => {
                // Convex when argument is affine
                if x.curvature().is_affine() {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Abs(x) | ExprKind::InducedNorm(x, _) => {
                // Convex when argument is affine
                if x.curvature().is_affine() {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Pos(x) => {
                // pos(x) = max(x, 0) is convex
                // Convex when x is affine OR when x is convex
                if x.curvature().is_convex() {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::NegPart(x) => {
                // neg(x) = max(-x, 0) is convex
                // Convex when x is affine OR when x is concave
                if x.curvature().is_concave() {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Maximum(exprs) => {
                // max(x_1, ..., x_n) is convex if all x_i are convex
                if exprs.iter().all(|e| e.curvature().is_convex()) {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Minimum(exprs) => {
                // min(x_1, ..., x_n) is concave if all x_i are concave
                if exprs.iter().all(|e| e.curvature().is_concave()) {
                    Curvature::Concave
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::QuadForm(x, p) => {
                // x^T P x: convex if P is PSD and x is affine
                //          concave if P is NSD and x is affine
                if !x.curvature().is_affine() {
                    return Curvature::Unknown;
                }
                let Some(p) = p.constant_value() else {
                    return Curvature::Unknown;
                };
                let Ok(x_shape) = x.try_shape() else {
                    return Curvature::Unknown;
                };
                let p_shape = p.shape();
                if x_shape.ndim() > 2
                    || x_shape.cols() != 1
                    || x_shape.rows() != p_shape.rows()
                    || p_shape.rows() != p_shape.cols()
                {
                    return Curvature::Unknown;
                }
                match semidefinite::analyze(p).map(|a| a.kind) {
                    Some(Definiteness::Zero) => Curvature::Constant,
                    Some(Definiteness::Psd) => Curvature::Convex,
                    Some(Definiteness::Nsd) => Curvature::Concave,
                    _ => Curvature::Unknown,
                }
            }
            ExprKind::SumSquares(x) => {
                // ||x||_2^2 is convex when x is affine
                if x.curvature().is_affine() {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::QuadOverLin(x, y) => {
                // ||x||_2^2 / y is convex when:
                // - x is affine
                // - y is concave and positive
                if x.curvature().is_affine() && y.curvature().is_concave() {
                    // Note: We'd need to check y > 0 at runtime
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }

            // Exponential cone atoms
            ExprKind::Exp(x) => {
                // exp(x) is convex when x is affine
                if x.curvature().is_affine() {
                    Curvature::Convex
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Log(x) => {
                // log(x) is concave when x is concave (and positive)
                if x.curvature().is_concave() {
                    Curvature::Concave
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Entropy(x) => {
                // -x*log(x) is concave when x is affine (and positive)
                if x.curvature().is_affine() {
                    Curvature::Concave
                } else {
                    Curvature::Unknown
                }
            }
            ExprKind::Power(x, p) => {
                let Some(kind) = PowerKind::classify(*p) else {
                    return Curvature::Unknown;
                };
                let curvature = x.curvature();
                match kind {
                    PowerKind::Zero if curvature != Curvature::Unknown => Curvature::Constant,
                    PowerKind::Identity => curvature,
                    PowerKind::Even
                        if curvature.is_affine()
                            || (curvature.is_convex() && x.sign().is_nonneg())
                            || (curvature.is_concave() && x.sign().is_nonpos()) =>
                    {
                        Curvature::Convex
                    }
                    // A convex nonlinear input needs a known nonnegative sign:
                    // imposing its lower bound through an epigraph is not exact.
                    PowerKind::Convex
                        if curvature.is_affine()
                            || (curvature.is_convex() && x.sign().is_nonneg()) =>
                    {
                        Curvature::Convex
                    }
                    PowerKind::Concave if curvature.is_concave() => Curvature::Concave,
                    PowerKind::Negative if curvature.is_concave() => Curvature::Convex,
                    _ => Curvature::Unknown,
                }
            }

            // Additional affine atoms
            ExprKind::Cumsum(x, _) => x.curvature(), // Affine operation
            ExprKind::Diag(x) => x.curvature(),      // Affine operation
        }
    }

    /// Check if this expression is convex.
    pub fn is_convex(&self) -> bool {
        self.curvature().is_convex()
    }

    /// Check if this expression is concave.
    pub fn is_concave(&self) -> bool {
        self.curvature().is_concave()
    }

    /// Check if this expression is affine.
    pub fn is_affine(&self) -> bool {
        self.curvature().is_affine()
    }
}

/// Handle multiplication curvature.
fn mul_curvature(a: &Expr, b: &Expr) -> Curvature {
    let ac = a.curvature();
    let bc = b.curvature();

    // Canonicalization still visits both operands when a coefficient is zero.
    if ac == Curvature::Unknown || bc == Curvature::Unknown {
        return Curvature::Unknown;
    }

    if ac.is_constant() && bc.is_constant() {
        return Curvature::Constant;
    }

    let (coefficient, other) = if ac.is_constant() {
        (a, bc)
    } else if bc.is_constant() {
        (b, ac)
    } else {
        return Curvature::Unknown;
    };

    match coefficient.sign() {
        Sign::Zero => Curvature::Constant,
        Sign::Nonnegative => other,
        Sign::Nonpositive => other.negate(),
        Sign::Unknown if other.is_affine() => Curvature::Affine,
        Sign::Unknown => Curvature::Unknown,
    }
}

/// Combine curvatures for stacking operations.
fn combine_all_curvatures(exprs: &[Expr]) -> Curvature {
    if exprs.is_empty() {
        return Curvature::Constant;
    }

    let mut result = Curvature::Constant;
    for e in exprs {
        result = add_curvature(result, e.curvature());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{abs, log, matmul, promote};
    use crate::expr::{VariableBuilder, constant, variable};

    #[test]
    fn test_curvature_basics() {
        assert!(Curvature::Constant.is_convex());
        assert!(Curvature::Constant.is_concave());
        assert!(Curvature::Constant.is_affine());

        assert!(Curvature::Affine.is_convex());
        assert!(Curvature::Affine.is_concave());
        assert!(Curvature::Affine.is_affine());

        assert!(Curvature::Convex.is_convex());
        assert!(!Curvature::Convex.is_concave());
        assert!(!Curvature::Convex.is_affine());

        assert!(!Curvature::Concave.is_convex());
        assert!(Curvature::Concave.is_concave());
        assert!(!Curvature::Concave.is_affine());
    }

    #[test]
    fn test_negate_curvature() {
        assert_eq!(Curvature::Convex.negate(), Curvature::Concave);
        assert_eq!(Curvature::Concave.negate(), Curvature::Convex);
        assert_eq!(Curvature::Affine.negate(), Curvature::Affine);
        assert_eq!(Curvature::Constant.negate(), Curvature::Constant);
    }

    #[test]
    fn test_add_curvature() {
        use Curvature::*;
        assert_eq!(add_curvature(Convex, Convex), Convex);
        assert_eq!(add_curvature(Concave, Concave), Concave);
        assert_eq!(add_curvature(Affine, Affine), Affine);
        assert_eq!(add_curvature(Convex, Affine), Convex);
        assert_eq!(add_curvature(Concave, Affine), Concave);
        assert_eq!(add_curvature(Convex, Concave), Unknown);
    }

    #[test]
    fn test_variable_is_affine() {
        let x = variable(5);
        assert!(x.is_affine());
        assert!(x.is_convex());
        assert!(x.is_concave());
    }

    #[test]
    fn test_constant_is_constant() {
        let c = constant(5.0);
        assert_eq!(c.curvature(), Curvature::Constant);
    }

    #[test]
    fn test_norm_is_convex() {
        let x = variable(5);
        let n = Expr::new(ExprKind::Norm2(x));
        assert_eq!(n.curvature(), Curvature::Convex);
        assert!(n.is_convex());
        assert!(!n.is_concave());
    }

    #[test]
    fn test_infinity_norm_composition() {
        let x = variable(3);
        let y = crate::abs(&x);
        assert!(crate::norm_inf(&y).is_convex());
        assert!(crate::norm_inf(&(-&y)).is_convex());
        assert_eq!(
            crate::norm_inf(&(y - constant(1.0))).curvature(),
            Curvature::Unknown
        );
    }

    #[test]
    fn test_neg_flips_curvature() {
        let x = variable(5);
        let n = Expr::new(ExprKind::Norm2(x));
        let neg_n = Expr::new(ExprKind::Neg(n));
        assert_eq!(neg_n.curvature(), Curvature::Concave);
    }

    #[test]
    fn test_constant_weight_curvature() {
        use Curvature::{Affine, Concave, Constant, Convex};

        for (weight, affine, convex, concave) in [
            (2.0, Affine, Convex, Concave),
            (-2.0, Affine, Concave, Convex),
            (0.0, Constant, Constant, Constant),
        ] {
            let cases = [
                (constant(weight), variable(())),
                (constant(weight), variable(2)),
                (constant(weight), variable((2, 2))),
                (constant(vec![weight]), variable(2)),
                (constant(vec![0.0, weight]), variable(2)),
                (promote(&constant(weight), 2), variable(2)),
                (
                    constant(nalgebra::DMatrix::from_vec(
                        2,
                        2,
                        vec![0.0, weight, 2.0 * weight, 0.0],
                    )),
                    variable((2, 2)),
                ),
                (
                    constant(nalgebra::DMatrix::from_vec(1, 2, vec![0.0, weight])),
                    variable((2, 2)),
                ),
                (
                    constant(nalgebra::DMatrix::from_vec(2, 1, vec![0.0, weight])),
                    variable((2, 2)),
                ),
            ];
            for (coefficient, x) in cases {
                for (expression, expected) in
                    [(x.clone(), affine), (abs(&x), convex), (-abs(&x), concave)]
                {
                    for product in [&coefficient * &expression, &expression * &coefficient] {
                        assert_eq!(product.curvature(), expected);
                        assert_eq!(product.shape(), x.shape());
                    }
                }
            }
        }
    }

    #[test]
    fn test_mixed_sign_weights_require_affine_operand() {
        let coefficient = constant(vec![-2.0, 3.0]);
        let x = variable(2);
        for (expression, expected) in [
            (x.clone(), Curvature::Affine),
            (abs(&x), Curvature::Unknown),
            (-abs(&x), Curvature::Unknown),
            (constant(vec![4.0, -5.0]), Curvature::Constant),
        ] {
            for product in [&coefficient * &expression, &expression * &coefficient] {
                assert_eq!(product.curvature(), expected);
            }
        }
    }

    #[test]
    fn test_compound_constant_weights_preserve_sign_rules() {
        let x = variable(2);
        let coefficient = -(constant(vec![0.0, 2.0]) + constant(1.0));
        for product in [&coefficient * abs(&x), abs(&x) * &coefficient] {
            assert_eq!(product.curvature(), Curvature::Concave);
        }
    }

    #[test]
    fn test_matmul_constant_sign_curvature() {
        use Curvature::{Affine, Concave, Constant, Convex};

        let x = variable((2, 2));
        for (weight, affine, convex, concave) in [
            (2.0, Affine, Convex, Concave),
            (-2.0, Affine, Concave, Convex),
            (0.0, Constant, Constant, Constant),
        ] {
            let coefficient = constant(nalgebra::DMatrix::from_vec(
                2,
                2,
                vec![0.0, weight, 2.0 * weight, 3.0 * weight],
            ));
            for (expression, expected) in
                [(x.clone(), affine), (abs(&x), convex), (log(&x), concave)]
            {
                for product in [
                    matmul(&coefficient, &expression),
                    matmul(&expression, &coefficient),
                ] {
                    assert_eq!(product.curvature(), expected);
                }
            }
        }
    }

    #[test]
    fn test_matmul_mixed_sign_weights_require_affine_operand() {
        let coefficient = constant(nalgebra::DMatrix::from_vec(2, 2, vec![-2.0, 3.0, 0.0, 1.0]));
        let x = variable((2, 2));
        for (expression, expected) in [
            (x.clone(), Curvature::Affine),
            (abs(&x), Curvature::Unknown),
            (log(&x), Curvature::Unknown),
            (coefficient.clone(), Curvature::Constant),
        ] {
            for product in [
                matmul(&coefficient, &expression),
                matmul(&expression, &coefficient),
            ] {
                assert_eq!(product.curvature(), expected);
            }
        }
    }

    #[test]
    fn test_matmul_zero_weights_preserve_unknown_curvature() {
        let x = variable((2, 2));
        let unknown = &x * &x;
        let zero = constant(nalgebra::DMatrix::from_vec(2, 2, vec![0.0; 4]));
        for product in [matmul(&zero, &unknown), matmul(&unknown, &zero)] {
            assert_eq!(product.curvature(), Curvature::Unknown);
        }
    }

    #[test]
    fn test_sign_constrained_variables_are_not_constant_weights() {
        let x = variable(2);
        for coefficient in [
            VariableBuilder::new(2).nonneg().build(),
            VariableBuilder::new(2).nonpos().build(),
        ] {
            for expression in [x.clone(), abs(&x)] {
                for product in [&coefficient * &expression, &expression * &coefficient] {
                    assert_eq!(product.curvature(), Curvature::Unknown);
                }
            }
        }
    }

    #[test]
    fn test_zero_weight_preserves_unknown_curvature() {
        for x in [variable(()), variable(2), variable((2, 2))] {
            let unknown = &x * &x;
            for zero in [constant(0.0), promote(&constant(0.0), x.shape())] {
                for product in [&zero * &unknown, &unknown * &zero] {
                    assert_eq!(product.curvature(), Curvature::Unknown);
                    assert_eq!((constant(0.0) * &product).curvature(), Curvature::Unknown);
                    assert_eq!((&product * constant(0.0)).curvature(), Curvature::Unknown);
                }
            }
        }
    }
}
