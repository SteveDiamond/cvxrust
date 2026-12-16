/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise arithmetic operators with broadcasting.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::atoms::broadcast::broadcast_exprs;

use super::{Array, Evaluable, Expr, ExprId, ExprKind, constant};

impl Neg for Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        Expr::new(ExprKind::Neg(self))
    }
}

impl Neg for &Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        Expr::new(ExprKind::Neg(self.clone()))
    }
}

impl Add for Expr {
    type Output = Expr;

    fn add(self, rhs: Expr) -> Expr {
        add_exprs(self, rhs)
    }
}

impl Add for &Expr {
    type Output = Expr;

    fn add(self, rhs: &Expr) -> Expr {
        add_exprs(self.clone(), rhs.clone())
    }
}

impl Add<&Expr> for Expr {
    type Output = Expr;

    fn add(self, rhs: &Expr) -> Expr {
        add_exprs(self, rhs.clone())
    }
}

impl Add<Expr> for &Expr {
    type Output = Expr;

    fn add(self, rhs: Expr) -> Expr {
        add_exprs(self.clone(), rhs)
    }
}

impl Sub for Expr {
    type Output = Expr;

    fn sub(self, rhs: Expr) -> Expr {
        sub_exprs(self, rhs)
    }
}

impl Sub for &Expr {
    type Output = Expr;

    fn sub(self, rhs: &Expr) -> Expr {
        sub_exprs(self.clone(), rhs.clone())
    }
}

impl Sub<&Expr> for Expr {
    type Output = Expr;

    fn sub(self, rhs: &Expr) -> Expr {
        sub_exprs(self, rhs.clone())
    }
}

impl Sub<Expr> for &Expr {
    type Output = Expr;

    fn sub(self, rhs: Expr) -> Expr {
        sub_exprs(self.clone(), rhs)
    }
}

impl Mul for Expr {
    type Output = Expr;

    fn mul(self, rhs: Expr) -> Expr {
        mul_exprs(self, rhs)
    }
}

impl Mul for &Expr {
    type Output = Expr;

    fn mul(self, rhs: &Expr) -> Expr {
        mul_exprs(self.clone(), rhs.clone())
    }
}

impl Mul<&Expr> for Expr {
    type Output = Expr;

    fn mul(self, rhs: &Expr) -> Expr {
        mul_exprs(self, rhs.clone())
    }
}

impl Mul<Expr> for &Expr {
    type Output = Expr;

    fn mul(self, rhs: Expr) -> Expr {
        mul_exprs(self.clone(), rhs)
    }
}

// Scalar multiplication
impl Mul<f64> for Expr {
    type Output = Expr;

    fn mul(self, rhs: f64) -> Expr {
        mul_exprs(constant(rhs), self)
    }
}

impl Mul<f64> for &Expr {
    type Output = Expr;

    fn mul(self, rhs: f64) -> Expr {
        mul_exprs(constant(rhs), self.clone())
    }
}

impl Mul<Expr> for f64 {
    type Output = Expr;

    fn mul(self, rhs: Expr) -> Expr {
        mul_exprs(constant(self), rhs)
    }
}

impl Mul<&Expr> for f64 {
    type Output = Expr;

    fn mul(self, rhs: &Expr) -> Expr {
        mul_exprs(constant(self), rhs.clone())
    }
}

/// Elementwise division by a constant scalar or array expression.
///
/// The divisor may contain constants, arithmetic, and shape operations.
/// Variables and nonlinear atoms are not supported in the divisor.
///
/// # Panics
///
/// Panics for unsupported divisors, incompatible shapes, zero or nonfinite
/// divisor entries, or entries whose reciprocals are nonfinite.
impl Div for Expr {
    type Output = Expr;

    fn div(self, rhs: Expr) -> Expr {
        div_exprs(self, rhs)
    }
}

impl Div for &Expr {
    type Output = Expr;

    fn div(self, rhs: &Expr) -> Expr {
        div_exprs(self.clone(), rhs.clone())
    }
}

impl Div<&Expr> for Expr {
    type Output = Expr;

    fn div(self, rhs: &Expr) -> Expr {
        div_exprs(self, rhs.clone())
    }
}

impl Div<Expr> for &Expr {
    type Output = Expr;

    fn div(self, rhs: Expr) -> Expr {
        div_exprs(self.clone(), rhs)
    }
}

impl Div<f64> for Expr {
    type Output = Expr;

    fn div(self, rhs: f64) -> Expr {
        div_exprs(self, constant(rhs))
    }
}

impl Div<f64> for &Expr {
    type Output = Expr;

    fn div(self, rhs: f64) -> Expr {
        div_exprs(self.clone(), constant(rhs))
    }
}

impl Div<Expr> for f64 {
    type Output = Expr;

    fn div(self, rhs: Expr) -> Expr {
        div_exprs(constant(self), rhs)
    }
}

impl Div<&Expr> for f64 {
    type Output = Expr;

    fn div(self, rhs: &Expr) -> Expr {
        div_exprs(constant(self), rhs.clone())
    }
}

fn add_exprs(lhs: Expr, rhs: Expr) -> Expr {
    let (lhs, rhs) = broadcast_exprs(lhs, rhs);
    Expr::new(ExprKind::Add(lhs, rhs))
}

fn sub_exprs(lhs: Expr, rhs: Expr) -> Expr {
    let (lhs, rhs) = broadcast_exprs(lhs, rhs);
    Expr::new(ExprKind::Add(lhs, -rhs))
}

fn mul_exprs(lhs: Expr, rhs: Expr) -> Expr {
    let (lhs, rhs) = broadcast_exprs(lhs, rhs);
    Expr::new(ExprKind::Mul(lhs, rhs))
}

fn div_exprs(lhs: Expr, rhs: Expr) -> Expr {
    assert!(
        is_constant_divisor(&rhs),
        "division requires a divisor built from constants, arithmetic, and shape operations"
    );
    let shape = rhs.shape();
    let value = rhs
        .value(&ConstantContext)
        .expect("constant divisor must evaluate successfully");
    let reciprocal = match value {
        Array::Scalar(value) => constant(checked_reciprocal(value)),
        Array::Dense(values) => constant(values.map(checked_reciprocal)),
        Array::Sparse(values) => {
            // Implicit sparse zeros are also invalid divisors.
            constant(crate::sparse::csc_to_dense(&values).map(checked_reciprocal))
        }
    };
    let reciprocal = if reciprocal.shape() == shape {
        reciprocal
    } else if shape.is_scalar_like() {
        crate::atoms::promote(&reciprocal, shape)
    } else {
        crate::atoms::reshape(&reciprocal, shape)
    };
    mul_exprs(lhs, reciprocal)
}

fn checked_reciprocal(value: f64) -> f64 {
    assert!(
        value.is_finite() && value != 0.0,
        "division requires finite, nonzero divisor entries"
    );
    let reciprocal = value.recip();
    assert!(reciprocal.is_finite(), "divisor reciprocals must be finite");
    reciprocal
}

fn is_constant_divisor(expr: &Expr) -> bool {
    // Nonlinear atoms can impose domains even when they contain no variables.
    match expr.kind() {
        ExprKind::Constant(_) => true,
        ExprKind::Add(a, b) | ExprKind::Mul(a, b) | ExprKind::MatMul(a, b) => {
            is_constant_divisor(a) && is_constant_divisor(b)
        }
        ExprKind::Neg(a)
        | ExprKind::Promote(a, _)
        | ExprKind::Sum(a, _)
        | ExprKind::Reshape(a, _)
        | ExprKind::Index(a, _)
        | ExprKind::Transpose(a)
        | ExprKind::Trace(a)
        | ExprKind::Cumsum(a, _)
        | ExprKind::Diag(a) => is_constant_divisor(a),
        ExprKind::VStack(exprs) | ExprKind::HStack(exprs) => exprs.iter().all(is_constant_divisor),
        _ => false,
    }
}

struct ConstantContext;

impl Evaluable for ConstantContext {
    fn primal(&self, _id: ExprId) -> Option<&Array> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::ConstantContext;
    use crate::atoms::{log, power, quad_over_lin, reshape};
    use crate::expr::{Shape, constant, variable};

    #[test]
    fn test_add() {
        let x = variable(5);
        let y = variable(5);
        let z = &x + &y;
        assert_eq!(z.shape(), Shape::vector(5));
    }

    #[test]
    fn test_sub() {
        let x = variable(5);
        let y = variable(5);
        let z = &x - &y;
        assert_eq!(z.shape(), Shape::vector(5));
    }

    #[test]
    fn test_neg() {
        let x = variable(5);
        let z = -&x;
        assert_eq!(z.shape(), Shape::vector(5));
    }

    #[test]
    fn test_scalar_mul() {
        let x = variable(5);
        let z = 2.0 * &x;
        assert_eq!(z.shape(), Shape::vector(5));

        let z = &x * 2.0;
        assert_eq!(z.shape(), Shape::vector(5));
    }

    #[test]
    fn test_division_owned_and_borrowed_operands() {
        let numerator = constant(vec![4.0, 8.0]);
        let divisor = constant(vec![2.0, 4.0]);
        for quotient in [
            &numerator / &divisor,
            numerator.clone() / &divisor,
            &numerator / divisor.clone(),
            numerator.clone() / divisor.clone(),
        ] {
            assert_eq!(quotient.shape(), numerator.shape());
            let values = quotient.value(&ConstantContext).unwrap();
            assert!((values[(0, 0)] - 2.0).abs() < 1e-12);
            assert!((values[(1, 0)] - 2.0).abs() < 1e-12);
        }
        for quotient in [&numerator / 2.0, numerator / 2.0] {
            let values = quotient.value(&ConstantContext).unwrap();
            assert!((values[(0, 0)] - 2.0).abs() < 1e-12);
            assert!((values[(1, 0)] - 4.0).abs() < 1e-12);
        }
        for quotient in [8.0 / &divisor, 8.0 / divisor] {
            let values = quotient.value(&ConstantContext).unwrap();
            assert!((values[(0, 0)] - 4.0).abs() < 1e-12);
            assert!((values[(1, 0)] - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_division_preserves_computed_divisor_shape() {
        let divisor = reshape(&(constant(vec![1.0, 3.0]) + constant(1.0)), 2);
        let quotient = constant(8.0) / divisor;
        assert_eq!(quotient.shape(), Shape::vector(2));
        let values = quotient.value(&ConstantContext).unwrap();
        assert!((values[(0, 0)] - 4.0).abs() < 1e-12);
        assert!((values[(1, 0)] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_division_rejects_invalid_entries() {
        let x = variable((2, 2));
        for value in [
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
        ] {
            assert!(std::panic::catch_unwind(|| &x / value).is_err());
            assert!(std::panic::catch_unwind(|| &x / constant(value)).is_err());
            assert!(
                std::panic::catch_unwind(|| {
                    &x / constant(nalgebra::DMatrix::from_vec(
                        2,
                        2,
                        vec![1.0, 2.0, value, 4.0],
                    ))
                })
                .is_err()
            );
        }
        let sparse_with_implicit_zeros = constant(nalgebra_sparse::CscMatrix::identity(2));
        assert!(std::panic::catch_unwind(|| &x / sparse_with_implicit_zeros).is_err());
    }

    #[test]
    fn test_division_rejects_variable_and_nonlinear_divisors() {
        let x = variable(2);
        for divisor in [
            variable(2),
            0.0 * &x + constant(1.0),
            power(&x, 0.0),
            quad_over_lin(&constant(1.0), &constant(-1.0)),
            power(&log(&constant(-1.0)), 0.0),
            constant(1.0) + power(&log(&constant(-1.0)), 0.0),
        ] {
            assert!(std::panic::catch_unwind(|| &x / divisor).is_err());
        }
    }

    #[test]
    #[should_panic]
    fn test_division_rejects_incompatible_shapes() {
        let _ = variable(2) / constant(vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_scalar_like_broadcast_shapes() {
        let x = variable((2, 2));
        let scalar = variable(());
        let row_scalar = constant(vec![1.0]);
        let matrix_scalar = constant(nalgebra::DMatrix::from_vec(1, 1, vec![1.0]));

        assert_eq!((&scalar + &x).shape(), Shape::matrix(2, 2));
        assert_eq!((&x - &row_scalar).shape(), Shape::matrix(2, 2));
        assert_eq!((&matrix_scalar * &x).shape(), Shape::matrix(2, 2));
    }

    #[test]
    fn test_row_and_column_broadcast_shapes() {
        let m = variable((2, 3));
        let row = variable((1, 3));
        let col = variable((2, 1));

        assert_eq!((&row + &m).shape(), Shape::matrix(2, 3));
        assert_eq!((&m - &row).shape(), Shape::matrix(2, 3));
        assert_eq!((&col * &m).shape(), Shape::matrix(2, 3));
        assert_eq!((&m + &col).shape(), Shape::matrix(2, 3));
    }

    #[test]
    fn test_mutual_row_and_column_broadcast_shape() {
        let row = variable((1, 3));
        let col = variable((2, 1));

        assert_eq!((&row + &col).shape(), Shape::matrix(2, 3));
        assert_eq!((&col * &row).shape(), Shape::matrix(2, 3));
    }

    #[test]
    #[should_panic(expected = "cannot broadcast shapes (2, 2) and (3, 3)")]
    fn test_incompatible_broadcast_panics_at_construction() {
        let c = constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
        let x = variable((3, 3));

        let _ = c * x;
    }
}
