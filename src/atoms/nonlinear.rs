/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Nonlinear atoms for convex optimization.
//!
//! These atoms have specific curvature properties (convex or concave)
//! and require DCP composition rules to be applied correctly.

use crate::atoms::broadcast::broadcast_elementwise_exprs;
use crate::expr::{Expr, ExprKind, InducedNorm};

// Norms (all convex)

/// Sum of absolute entries, including for a matrix.
///
/// For the maximum absolute column sum, use [`norm`] with `p = 1.0`.
pub fn norm1(x: &Expr) -> Expr {
    Expr::new(ExprKind::Norm1(x.clone()))
}

/// Euclidean norm of a vector, row or column. The norm of a scalar is its
/// absolute value.
///
/// # Panics
///
/// Panics for matrices with multiple rows and columns. Their spectral norm
/// is unsupported. Use [`norm_fro`] for the Euclidean norm of all entries.
pub fn norm2(x: &Expr) -> Expr {
    // Defer malformed operands to the usual evaluation and validation checks.
    if let Ok(shape) = x.try_shape() {
        assert!(
            !shape.is_matrix() || shape.rows() <= 1 || shape.cols() <= 1,
            "matrix spectral norm is unsupported"
        );
    }
    norm_fro(x)
}

/// Frobenius norm `||X||_F`, the Euclidean norm of all entries.
///
/// This also accepts vectors and scalars. An empty input has norm zero.
pub fn norm_fro(x: &Expr) -> Expr {
    Expr::new(ExprKind::Norm2(x.clone()))
}

/// Largest absolute entry, including for a matrix.
///
/// For the maximum absolute row sum, use [`norm`] with `p = f64::INFINITY`.
pub fn norm_inf(x: &Expr) -> Expr {
    Expr::new(ExprKind::NormInf(x.clone()))
}

/// Vector p-norm or induced matrix norm.
///
/// | `p` | Vector | Matrix |
/// | --- | --- | --- |
/// | `1.0` | Sum of absolute entries | Maximum absolute column sum |
/// | `2.0` | Euclidean norm | Spectral norm for a single row or column |
/// | `f64::INFINITY` | Largest absolute entry | Maximum absolute row sum |
///
/// The norm of a scalar is its absolute value. Empty inputs have norm zero.
/// Use [`norm_fro`] for the Euclidean norm of all matrix entries.
///
/// # Panics
///
/// Panics if `p` is unsupported, or if `p = 2.0` and the matrix has multiple
/// rows and columns.
///
/// # Example
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(5);
/// let length = norm(&x, 2.0);
/// let a = variable((3, 4));
/// let max_column_sum = norm(&a, 1.0);
/// let frobenius = norm_fro(&a);
/// ```
pub fn norm(x: &Expr, p: f64) -> Expr {
    if p == 2.0 {
        return norm2(x);
    }
    // Columns use the vector norms. For a single row the two orders swap.
    // Reduce empty inputs directly to keep the domains of their operands.
    let matrix = x
        .try_shape()
        .ok()
        .filter(|s| s.is_matrix() && s.rows() > 0 && s.cols() > 1);
    match (p, matrix) {
        (1.0, Some(s)) if s.rows() == 1 => norm_inf(x),
        (1.0, Some(_)) => Expr::new(ExprKind::InducedNorm(x.clone(), InducedNorm::One)),
        (1.0, None) => norm1(x),
        (f64::INFINITY, Some(s)) if s.rows() == 1 => norm1(x),
        (f64::INFINITY, Some(_)) => {
            Expr::new(ExprKind::InducedNorm(x.clone(), InducedNorm::Infinity))
        }
        (f64::INFINITY, None) => norm_inf(x),
        _ => panic!("unsupported norm order {p}, expected 1, 2 or positive infinity"),
    }
}

// Element-wise atoms

/// Absolute value: `|x|` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Increasing for `x >= 0`, decreasing for `x <= 0`
pub fn abs(x: &Expr) -> Expr {
    Expr::new(ExprKind::Abs(x.clone()))
}

/// Positive part: `max(x, 0)` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Increasing
pub fn pos(x: &Expr) -> Expr {
    Expr::new(ExprKind::Pos(x.clone()))
}

/// Negative part: `max(-x, 0)` (element-wise).
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Decreasing
pub fn neg_part(x: &Expr) -> Expr {
    Expr::new(ExprKind::NegPart(x.clone()))
}

// Maximum and minimum

/// Elementwise maximum of expressions, with broadcasting.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn maximum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    let exprs: Vec<_> = exprs.into_iter().collect();
    assert!(
        !exprs.is_empty(),
        "maximum requires at least one expression"
    );
    if exprs.len() == 1 {
        return exprs.into_iter().next().unwrap();
    }
    let (_, exprs) = broadcast_elementwise_exprs(exprs);
    Expr::new(ExprKind::Maximum(exprs))
}

/// Elementwise minimum of expressions, with broadcasting.
///
/// # Panics
///
/// Panics on an empty input or incompatible shapes.
pub fn minimum(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    let exprs: Vec<_> = exprs.into_iter().collect();
    assert!(
        !exprs.is_empty(),
        "minimum requires at least one expression"
    );
    if exprs.len() == 1 {
        return exprs.into_iter().next().unwrap();
    }
    let (_, exprs) = broadcast_elementwise_exprs(exprs);
    Expr::new(ExprKind::Minimum(exprs))
}

// Quadratic atoms

/// Quadratic form `x^T P x`.
///
/// `x` must be affine and scalar, a vector, or a column matrix. `P` must be a
/// matching constant symmetric matrix; scalar `P` denotes a `1 x 1` matrix.
/// Convex and nonnegative for PSD `P`; concave and nonpositive for NSD `P`.
///
/// Scalar, dense, and sparse matrices are supported, including singular matrices.
/// Sparse matrices are converted to dense.
///
/// Eigenvalue signs allow roundoff `tau = 16 * n * f64::EPSILON * rho`, where
/// `rho` is the largest absolute eigenvalue. Accepted wrong-sign eigenvalues are
/// set to zero for solving; evaluation uses the original `P`. This correction
/// changes values by at most `tau * ||x||_2^2`, apart from floating-point error.
pub fn quad_form(x: &Expr, p: &Expr) -> Expr {
    Expr::new(ExprKind::QuadForm(x.clone(), p.clone()))
}

/// Sum of squares of all entries.
///
/// For vectors, this is `x^T x = ||x||_2^2`; for matrices, it is `||x||_F^2`.
///
/// Properties:
/// - Curvature: Convex
/// - Sign: Non-negative
/// - Monotonicity: Increasing for `x >= 0`, decreasing for `x <= 0`
///
/// For affine vectors, this is equivalent to `quad_form(x, I)` with identity `I`.
pub fn sum_squares(x: &Expr) -> Expr {
    Expr::new(ExprKind::SumSquares(x.clone()))
}

/// Sum of squares of all entries of `x`, divided by scalar `y`.
///
/// Properties:
/// - Curvature: Convex (when x is affine and y is concave and positive)
/// - Sign: Non-negative
/// - Domain: `y > 0`
///
/// This is a perspective function and is jointly convex in (x, y).
pub fn quad_over_lin(x: &Expr, y: &Expr) -> Expr {
    Expr::new(ExprKind::QuadOverLin(x.clone(), y.clone()))
}

/// Exponential function (elementwise): `exp(x)`.
///
/// Convex when x is affine.
pub fn exp(x: &Expr) -> Expr {
    Expr::new(ExprKind::Exp(x.clone()))
}

/// Natural logarithm (elementwise): `log(x)`.
///
/// Concave when x is concave (and positive).
pub fn log(x: &Expr) -> Expr {
    Expr::new(ExprKind::Log(x.clone()))
}

/// Entropy (elementwise): `-x * log(x)`.
///
/// Concave when x is affine (and positive).
/// Note: v1.0 implementation is simplified for scalar/small vectors.
pub fn entropy(x: &Expr) -> Expr {
    Expr::new(ExprKind::Entropy(x.clone()))
}

/// Power function (elementwise): `x^p`.
///
/// Requires finite `p`. Uses native power cones and enforces domains elementwise.
///
/// - `p = 0`: Elementwise ones for a DCP input; child domains are retained.
/// - `p = 1`: Identity, preserving child curvature and domains.
/// - Positive even integer: Convex for affine, nonnegative convex, or nonpositive
///   concave `x`; negative inputs are allowed.
/// - Other `p > 1`: Convex for affine or nonnegative convex `x`, with `x >= 0`.
/// - `0 < p < 1`: Concave for concave `x`, with `x >= 0`.
/// - `p < 0`: Convex for concave `x`, with `x > 0`.
///
/// ```
/// use cvxrust::prelude::*;
/// let x = variable(());
/// assert_eq!(power(&abs(&x), 3.0).curvature(), Curvature::Convex);
/// assert_eq!(sqrt(&log(&x)).curvature(), Curvature::Concave);
/// ```
pub fn power(x: &Expr, p: f64) -> Expr {
    Expr::new(ExprKind::Power(x.clone(), p))
}

/// Square root: `sqrt(x) = x^(0.5)`.
///
/// Concave for concave `x`, with domain `x >= 0`; see [`power`].
pub fn sqrt(x: &Expr) -> Expr {
    power(x, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{promote, transpose};
    use crate::dcp::Curvature;
    use crate::expr::{Shape, constant, variable};
    use crate::sparse::dense_to_csc;
    use crate::{Problem, Result, SolveStatus};
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use nalgebra::DMatrix;

    // Maximizing t with ||t X|| <= ||X|| must give t = 1 for every nonzero X.
    fn check_norm(t: &Expr, expr: Expr, expected: f64) -> Result<()> {
        assert!(expr.shape().is_scalar());
        assert!(expr.is_nonneg());
        assert_eq!(expr.curvature(), Curvature::Convex);
        let solution = Problem::maximize(t.clone())
            .subject_to([expr.le(expected)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(
            expr.value(&solution)?.as_scalar()?,
            expected,
            epsilon = 1e-6
        );
        Ok(())
    }

    #[test]
    fn matrix_norms_distinguish_rows_columns_and_entries() -> Result<()> {
        let t = variable(());
        let entries = vec![1.0, -4.0, -2.0, 5.0, 3.0, -6.0];
        let x = &t * constant(DMatrix::from_vec(2, 3, entries));
        let xt = transpose(&x);
        // Absolute column sums are 5, 7, 9. Absolute row sums are 6, 15.
        for (expr, expected) in [
            (norm(&x, 1.0), 9.0),
            (norm(&x, f64::INFINITY), 15.0),
            (norm(&xt, 1.0), 15.0),
            (norm(&xt, f64::INFINITY), 9.0),
            (norm1(&x), 21.0),
            (norm_inf(&x), 6.0),
            (norm_fro(&x), 91.0_f64.sqrt()),
        ] {
            check_norm(&t, expr, expected)?;
        }
        Ok(())
    }

    #[test]
    fn vector_and_single_axis_norms() -> Result<()> {
        let col = DMatrix::from_vec(2, 1, vec![-3.0, 4.0]);
        for (values, one, two, inf) in [
            (constant(-3.0), 3.0, 3.0, 3.0),
            (constant(vec![-3.0, 4.0]), 7.0, 5.0, 4.0),
            (constant(col.transpose()), 4.0, 5.0, 7.0),
            (constant(col), 7.0, 5.0, 4.0),
            (constant(DMatrix::from_element(1, 1, -3.0)), 3.0, 3.0, 3.0),
        ] {
            let t = variable(());
            let x = &t * values;
            check_norm(&t, norm(&x, 1.0), one)?;
            check_norm(&t, norm(&x, 2.0), two)?;
            check_norm(&t, norm(&x, f64::INFINITY), inf)?;
        }
        Ok(())
    }

    #[test]
    fn empty_norms_preserve_their_variables() -> Result<()> {
        for shape in [
            Shape::vector(0),
            Shape::matrix(0, 0),
            Shape::matrix(0, 3),
            Shape::matrix(3, 0),
        ] {
            let x = variable(shape);
            for expr in [
                norm(&x, 1.0),
                norm(&x, 2.0),
                norm(&x, f64::INFINITY),
                norm_fro(&x),
            ] {
                assert_eq!(expr.variables(), x.variables());
                let solution = Problem::minimize(expr.clone()).solve()?;
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-6);
                assert_abs_diff_eq!(expr.value(&solution)?.as_scalar()?, 0.0, epsilon = 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn matrix_norms_retain_infeasible_domains() -> Result<()> {
        let invalid = power(&log(&constant(-1.0)), 0.0);
        for shape in [(2, 3), (0, 3), (3, 0)] {
            let x = promote(&invalid, shape);
            for expr in [norm(&x, 1.0), norm(&x, f64::INFINITY), norm_fro(&x)] {
                let solution = Problem::minimize(expr).solve()?;
                assert_eq!(solution.status, SolveStatus::Infeasible);
            }
        }
        Ok(())
    }

    #[test]
    fn frobenius_norm_handles_extreme_scales() -> Result<()> {
        let solution = Problem::minimize(constant(0.0)).solve()?;
        for scale in [1e-200, 1e200] {
            let matrix = DMatrix::from_vec(2, 2, vec![3.0 * scale, 0.0, 0.0, -4.0 * scale]);
            for x in [constant(dense_to_csc(&matrix)), constant(matrix)] {
                let value = norm_fro(&x).value(&solution)?.as_scalar()?;
                assert_relative_eq!(value, 5.0 * scale, epsilon = 0.0, max_relative = 1e-14);
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_norm_orders_panic() {
        let x = variable(3);
        for p in [0.0, -1.0, 3.0, f64::NEG_INFINITY, f64::NAN] {
            assert!(std::panic::catch_unwind(|| norm(&x, p)).is_err());
        }
    }

    #[test]
    #[should_panic(expected = "matrix spectral norm is unsupported")]
    fn norm2_rejects_matrix_spectral_norm() {
        norm2(&variable((2, 3)));
    }

    #[test]
    #[should_panic(expected = "matrix spectral norm is unsupported")]
    fn norm_rejects_matrix_spectral_norm() {
        norm(&variable((2, 3)), 2.0);
    }

    #[test]
    fn test_norm2_convex() {
        let x = variable(5);
        let n = norm2(&x);
        assert_eq!(n.curvature(), Curvature::Convex);
        assert!(n.is_nonneg());
    }

    #[test]
    fn test_norm1_convex() {
        let x = variable(5);
        let n = norm1(&x);
        assert_eq!(n.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_abs_convex() {
        let x = variable(5);
        let a = abs(&x);
        assert_eq!(a.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_pos_convex() {
        let x = variable(5);
        let p = pos(&x);
        assert_eq!(p.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_maximum_convex() {
        let x = variable(5);
        let y = variable(5);
        let m = maximum([x, y]);
        assert_eq!(m.curvature(), Curvature::Convex);
    }

    #[test]
    #[should_panic(expected = "maximum requires at least one expression")]
    fn test_maximum_empty_panics() {
        let _ = maximum(Vec::new());
    }

    #[test]
    fn test_maximum_single_expression_is_identity() {
        let x = variable(5);
        let m = maximum(vec![x.clone()]);
        assert_eq!(m.id(), x.id());
        assert_eq!(m.shape(), x.shape());
        assert_eq!(m.variables(), x.variables());
    }

    #[test]
    fn test_maximum_broadcasts_scalar_to_vector() {
        let x = variable(5);
        let y = variable(());
        let m = maximum(vec![x, y]);
        assert_eq!(m.shape(), Shape::vector(5));
    }

    #[test]
    fn test_maximum_three_args_stays_flat() {
        let x = variable(5);
        let y = variable(5);
        let z = variable(());
        let m = maximum(vec![x, y, z]);

        match m.kind() {
            ExprKind::Maximum(args) => {
                assert_eq!(args.len(), 3);
                assert!(args.iter().all(|arg| arg.shape() == Shape::vector(5)));
                assert!(!matches!(args[0].kind(), ExprKind::Maximum(_)));
            }
            _ => panic!("expected maximum expression"),
        }
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
    fn test_maximum_incompatible_shapes_panic() {
        let x = variable(2);
        let y = variable(3);
        let _ = maximum(vec![x, y]);
    }

    #[test]
    fn test_minimum_concave() {
        let m = minimum((0..2).map(|_| variable(5)));
        assert_eq!(m.curvature(), Curvature::Concave);
    }

    #[test]
    #[should_panic(expected = "minimum requires at least one expression")]
    fn test_minimum_empty_panics() {
        let _ = minimum(Vec::new());
    }

    #[test]
    fn test_minimum_single_expression_is_identity() {
        let x = variable(5);
        let m = minimum(vec![x.clone()]);
        assert_eq!(m.id(), x.id());
        assert_eq!(m.shape(), x.shape());
        assert_eq!(m.variables(), x.variables());
    }

    #[test]
    fn test_minimum_broadcasts_scalar_to_vector() {
        let x = variable(5);
        let y = variable(());
        let m = minimum(vec![x, y]);
        assert_eq!(m.shape(), Shape::vector(5));
    }

    #[test]
    fn test_minimum_three_args_stays_flat() {
        let x = variable(5);
        let y = variable(5);
        let z = variable(());
        let m = minimum(vec![x, y, z]);

        match m.kind() {
            ExprKind::Minimum(args) => {
                assert_eq!(args.len(), 3);
                assert!(args.iter().all(|arg| arg.shape() == Shape::vector(5)));
                assert!(!matches!(args[0].kind(), ExprKind::Minimum(_)));
            }
            _ => panic!("expected minimum expression"),
        }
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2,) and (3,)")]
    fn test_minimum_incompatible_shapes_panic() {
        let x = variable(2);
        let y = variable(3);
        let _ = minimum(vec![x, y]);
    }

    #[test]
    fn test_sum_squares_convex() {
        let x = variable(5);
        let s = sum_squares(&x);
        assert_eq!(s.curvature(), Curvature::Convex);
        assert!(s.is_nonneg());
    }

    #[test]
    fn test_quad_form_psd() {
        let x = variable(2);
        // Identity matrix is PSD
        let p = constant(DMatrix::identity(2, 2));
        let q = quad_form(&x, &p);
        assert_eq!(q.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_norm_of_affine_is_convex() {
        let x = variable(5);
        let y = variable(5);
        // x + y is affine
        let z = &x + &y;
        let n = norm2(&z);
        // norm2 of affine is convex
        assert_eq!(n.curvature(), Curvature::Convex);
    }

    #[test]
    fn test_norm_of_convex_is_unknown() {
        let x = variable(5);
        let n1 = norm2(&x);
        // norm2(norm2(x)) - norm of convex is unknown (not DCP)
        let n2 = norm2(&n1);
        assert_eq!(n2.curvature(), Curvature::Unknown);
    }
}
