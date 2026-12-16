/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Dense, sparse, and scalar storage for expression values.

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use super::semidefinite::{self, Definiteness};
use super::shape::Shape;

/// Form `(P + P^T) / 2` with stable averaging.
pub(crate) fn symmetric_part(matrix: &DMatrix<f64>) -> DMatrix<f64> {
    debug_assert!(matrix.is_square());
    let mut symmetric = matrix.clone();
    for i in 0..matrix.nrows() {
        for j in (i + 1)..matrix.ncols() {
            let value = matrix[(i, j)].midpoint(matrix[(j, i)]);
            symmetric[(i, j)] = value;
            symmetric[(j, i)] = value;
        }
    }
    symmetric
}

/// Efficient array storage (dense or sparse).
#[derive(Debug, Clone)]
pub enum Array {
    /// Dense matrix storage.
    Dense(DMatrix<f64>),
    /// Sparse CSC matrix storage.
    Sparse(CscMatrix<f64>),
    /// Scalar value.
    Scalar(f64),
}

impl Array {
    /// Return the storage shape. A vector of length `n` is stored as an
    /// `n` by `1` matrix. Use [`Expr::shape`](crate::Expr::shape) for its rank.
    pub fn shape(&self) -> Shape {
        match self {
            Array::Dense(m) => Shape::matrix(m.nrows(), m.ncols()),
            Array::Sparse(m) => Shape::matrix(m.nrows(), m.ncols()),
            Array::Scalar(_) => Shape::scalar(),
        }
    }

    /// Get the total number of elements.
    pub fn size(&self) -> usize {
        match self {
            Array::Dense(m) => m.nrows() * m.ncols(),
            Array::Sparse(m) => m.nrows() * m.ncols(),
            Array::Scalar(_) => 1,
        }
    }

    /// Extract the only entry of a scalar, length-one vector, or 1 x 1 matrix.
    ///
    /// An implicit entry in a sparse 1 x 1 matrix has value zero.
    ///
    /// # Errors
    ///
    /// Returns [`crate::CvxError::ShapeMismatch`] for empty arrays and arrays
    /// with more than one entry.
    pub fn as_scalar(&self) -> crate::Result<f64> {
        self.scalar_entry()
            .ok_or_else(|| crate::CvxError::ShapeMismatch {
                expected: "exactly one entry".into(),
                got: self.shape().to_string(),
            })
    }

    pub(crate) fn scalar_entry(&self) -> Option<f64> {
        match self {
            Array::Scalar(v) => Some(*v),
            Array::Dense(m) if m.nrows() == 1 && m.ncols() == 1 => Some(m[(0, 0)]),
            Array::Sparse(m) if m.nrows() == 1 && m.ncols() == 1 => {
                Some(m.values().first().copied().unwrap_or(0.0))
            }
            _ => None,
        }
    }

    /// Check if all elements are non-negative.
    pub fn is_nonneg(&self) -> bool {
        match self {
            Array::Scalar(v) => *v >= 0.0,
            Array::Dense(m) => m.iter().all(|&v| v >= 0.0),
            Array::Sparse(m) => m.values().iter().all(|&v| v >= 0.0),
        }
    }

    /// Check if all elements are non-positive.
    pub fn is_nonpos(&self) -> bool {
        match self {
            Array::Scalar(v) => *v <= 0.0,
            Array::Dense(m) => m.iter().all(|&v| v <= 0.0),
            Array::Sparse(m) => {
                // For sparse, zeros are implicitly non-positive
                m.values().iter().all(|&v| v <= 0.0)
            }
        }
    }

    /// Check positive semidefiniteness within floating-point roundoff.
    ///
    /// Returns `None` for nonsquare, nonsymmetric, or nonfinite inputs, or if
    /// numerical analysis fails.
    pub fn is_psd(&self) -> Option<bool> {
        semidefinite::analyze(self)
            .map(|analysis| matches!(analysis.kind, Definiteness::Zero | Definiteness::Psd))
    }
}

impl From<f64> for Array {
    fn from(v: f64) -> Self {
        Array::Scalar(v)
    }
}

impl From<Vec<f64>> for Array {
    fn from(v: Vec<f64>) -> Self {
        Array::Dense(DMatrix::from_vec(v.len(), 1, v))
    }
}

impl From<i32> for Array {
    fn from(value: i32) -> Self {
        Self::Scalar(value.into())
    }
}

impl From<&[f64]> for Array {
    fn from(values: &[f64]) -> Self {
        Self::Dense(DMatrix::from_column_slice(values.len(), 1, values))
    }
}

impl From<CscMatrix<f64>> for Array {
    fn from(matrix: CscMatrix<f64>) -> Self {
        Self::Sparse(matrix)
    }
}

impl From<DMatrix<f64>> for Array {
    fn from(m: DMatrix<f64>) -> Self {
        Array::Dense(m)
    }
}

impl std::ops::Index<(usize, usize)> for Array {
    type Output = f64;

    fn index(&self, (row, col): (usize, usize)) -> &f64 {
        match self {
            Array::Dense(m) => &m[(row, col)],
            Array::Scalar(v) => {
                assert!(row == 0 && col == 0, "scalar index out of bounds");
                v
            }
            Array::Sparse(_) => panic!("use Array::Dense for indexing"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_array_scalar() {
        let arr = Array::Scalar(5.0);
        assert_eq!(arr.as_scalar().unwrap().to_bits(), 5.0_f64.to_bits());
        assert!(arr.is_nonneg());
        assert!(!arr.is_nonpos());
    }

    #[test]
    fn test_scalar_extraction_preserves_storage_values() {
        use crate::sparse::csc_from_triplets;

        for value in [-3.0, 0.0, 2.0] {
            for array in [
                Array::Scalar(value),
                Array::Dense(DMatrix::from_element(1, 1, value)),
                Array::Sparse(csc_from_triplets(1, 1, vec![0], vec![0], vec![value])),
            ] {
                assert_abs_diff_eq!(array.as_scalar().unwrap(), value, epsilon = 1e-12);
            }
        }
        assert_abs_diff_eq!(
            Array::Sparse(CscMatrix::zeros(1, 1)).as_scalar().unwrap(),
            0.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn test_scalar_extraction_rejects_empty_and_multi_entry_arrays() {
        for (rows, cols) in [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)] {
            for array in [
                Array::Dense(DMatrix::zeros(rows, cols)),
                Array::Sparse(CscMatrix::zeros(rows, cols)),
            ] {
                assert!(matches!(
                    array.as_scalar(),
                    Err(crate::CvxError::ShapeMismatch { got, .. })
                        if got == array.shape().to_string()
                ));
            }
        }
    }

    #[test]
    fn test_array_from_vec() {
        let arr = Array::from(vec![1.0, 2.0, 3.0]);
        assert_eq!(arr.shape(), Shape::matrix(3, 1));
        assert!(arr.is_nonneg());
    }

    #[test]
    fn test_array_semidefinite_status() {
        use crate::dcp::PsdStatus;
        use crate::sparse::dense_to_csc;

        for (entries, psd, status) in [
            ([1.0, 0.0], Some(true), PsdStatus::Psd),
            ([-1.0, 0.0], Some(false), PsdStatus::Nsd),
            ([0.0, 0.0], Some(true), PsdStatus::Psd),
            ([1.0, -1.0], Some(false), PsdStatus::Neither),
            ([1.0, f64::NAN], None, PsdStatus::Neither),
        ] {
            let matrix = DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(&entries));
            for array in [Array::Sparse(dense_to_csc(&matrix)), Array::Dense(matrix)] {
                assert_eq!(array.is_psd(), psd);
                assert_eq!(PsdStatus::of_array(&array), status);
            }
        }
        assert_eq!(Array::Dense(DMatrix::zeros(2, 3)).is_psd(), None);
        assert_eq!(Array::Scalar(f64::INFINITY).is_psd(), None);
    }
}
