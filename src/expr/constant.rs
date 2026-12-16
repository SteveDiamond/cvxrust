/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Numeric constants and common filled arrays.

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use super::expression::{ConstantData, Expr, ExprKind};
use super::{Array, Shape};

mod sealed {
    pub trait Sealed {}
}

/// A scalar, vector, or matrix accepted by [`constant`].
///
/// Implemented for `f64`, `i32`, `Vec<f64>`, `&[f64]`, `DMatrix<f64>`,
/// and `CscMatrix<f64>`. This trait is sealed.
pub trait ConstantInput: sealed::Sealed + Into<Expr> {}

macro_rules! constant_inputs {
    ($($ty:ty),*) => {$(
        impl sealed::Sealed for $ty {}
        impl ConstantInput for $ty {}
    )*};
}

constant_inputs!(f64, i32, Vec<f64>, &[f64], DMatrix<f64>, CscMatrix<f64>);

/// Create a scalar, vector, or matrix constant.
///
/// Vectors retain rank one. Matrices retain both axes, including a single
/// column. `DMatrix::from_vec` takes entries in column-major order.
///
/// ```
/// use cvxrust::{constant, Shape};
/// use nalgebra::DMatrix;
///
/// let x = constant(vec![1.0, 2.0]);
/// let a = constant(DMatrix::from_vec(2, 1, vec![1.0, 2.0]));
/// assert_eq!(x.shape(), Shape::vector(2));
/// assert_eq!(a.shape(), Shape::matrix(2, 1));
/// ```
pub fn constant(value: impl ConstantInput) -> Expr {
    value.into()
}

fn literal(shape: Shape, value: impl Into<Array>) -> Expr {
    Expr::new(ExprKind::Constant(ConstantData {
        shape,
        value: value.into(),
    }))
}

impl From<f64> for Expr {
    fn from(value: f64) -> Self {
        literal(Shape::scalar(), value)
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        literal(Shape::scalar(), value)
    }
}

impl From<Vec<f64>> for Expr {
    fn from(values: Vec<f64>) -> Self {
        literal(Shape::vector(values.len()), values)
    }
}

impl From<&[f64]> for Expr {
    fn from(values: &[f64]) -> Self {
        literal(Shape::vector(values.len()), values)
    }
}

impl From<DMatrix<f64>> for Expr {
    fn from(matrix: DMatrix<f64>) -> Self {
        literal(Shape::matrix(matrix.nrows(), matrix.ncols()), matrix)
    }
}

impl From<CscMatrix<f64>> for Expr {
    fn from(matrix: CscMatrix<f64>) -> Self {
        literal(Shape::matrix(matrix.nrows(), matrix.ncols()), matrix)
    }
}

/// Create a constant filled with zeros.
pub fn zeros(shape: impl Into<Shape>) -> Expr {
    filled_constant(shape.into(), 0.0)
}

/// Create a constant filled with ones.
pub fn ones(shape: impl Into<Shape>) -> Expr {
    filled_constant(shape.into(), 1.0)
}

fn filled_constant(shape: Shape, value: f64) -> Expr {
    match shape.ndim() {
        0 => constant(value),
        1 => constant(vec![value; shape.rows()]),
        2 => constant(DMatrix::from_element(shape.rows(), shape.cols(), value)),
        // Preserve the full shape so value() and solve() can report the invalid rank.
        _ => Expr::new(ExprKind::Promote(constant(value), shape)),
    }
}

/// Create the `n` by `n` identity matrix.
pub fn eye(n: usize) -> Expr {
    constant(DMatrix::identity(n, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_scalar() {
        let c = constant(5.0);
        if let ExprKind::Constant(data) = c.kind() {
            assert_eq!(data.value.as_scalar().unwrap().to_bits(), 5.0_f64.to_bits());
        } else {
            panic!("Expected Constant");
        }
    }

    #[test]
    fn test_constant_vec() {
        let c = constant(vec![1.0, 2.0, 3.0]);
        assert_eq!(c.shape(), Shape::vector(3));
    }

    #[test]
    fn test_zeros() {
        let z = zeros((3, 4));
        assert_eq!(z.shape(), Shape::matrix(3, 4));
        if let ExprKind::Constant(data) = z.kind() {
            assert!(data.value.is_nonneg());
            assert!(data.value.is_nonpos());
        } else {
            panic!("Expected Constant");
        }
    }

    #[test]
    fn test_ones() {
        let o = ones(5);
        assert_eq!(o.shape(), Shape::vector(5));
    }

    #[test]
    fn test_eye() {
        let e = eye(3);
        assert_eq!(e.shape(), Shape::matrix(3, 3));
    }

    #[test]
    fn test_into_constant() {
        let _: Expr = 5.0.into();
        let _: Expr = vec![1.0, 2.0].into();
    }
}
