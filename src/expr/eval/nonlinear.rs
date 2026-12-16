/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Numerical evaluation of nonlinear atoms.

use super::Array;
use super::affine::arr_to_dense;
use super::broadcast::broadcast_arrays;
use crate::expr::{InducedNorm, Shape};

fn stored_values(a: &Array) -> &[f64] {
    match a {
        Array::Scalar(v) => std::slice::from_ref(v),
        Array::Dense(m) => m.as_slice(),
        Array::Sparse(m) => m.values(),
    }
}

pub(super) fn eval_norm1(a: &Array) -> f64 {
    stored_values(a).iter().map(|x| x.abs()).sum()
}

pub(super) fn eval_norminf(a: &Array) -> f64 {
    max_abs(stored_values(a).iter().copied())
}

fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut largest = 0.0_f64;
    for value in values {
        // f64::max would silently discard a NaN entry.
        if value.is_nan() {
            return f64::NAN;
        }
        largest = largest.max(value.abs());
    }
    largest
}

pub(super) fn eval_induced_norm(a: &Array, order: InducedNorm) -> f64 {
    match (a, order) {
        (Array::Scalar(v), _) => v.abs(),
        (Array::Dense(m), InducedNorm::One) => {
            max_abs(m.column_iter().map(|col| col.iter().map(|x| x.abs()).sum()))
        }
        (Array::Dense(m), InducedNorm::Infinity) => {
            max_abs(m.row_iter().map(|row| row.iter().map(|x| x.abs()).sum()))
        }
        (Array::Sparse(m), InducedNorm::One) => max_abs(
            m.col_iter()
                .map(|col| col.values().iter().map(|x| x.abs()).sum()),
        ),
        (Array::Sparse(m), InducedNorm::Infinity) => {
            // A CSC matrix may have many more rows than stored entries.
            let mut rows = std::collections::HashMap::new();
            for (row, _, value) in m.triplet_iter() {
                *rows.entry(row).or_insert(0.0) += value.abs();
            }
            max_abs(rows.into_values())
        }
    }
}

// The sum of squares is (sum + residual) * scale^2. Keep the low bits
// separate for division to avoid rounding the numerator twice.
struct ScaledSquares {
    sum: f64,
    residual: f64,
    scale: f64,
}

// Return the rounded sum and its lost low bits (FastTwoSum).
fn add_with_error(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let error = if a.abs() >= b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    };
    (sum, error)
}

fn scaled_squares(a: &Array) -> ScaledSquares {
    let largest = eval_norminf(a);
    if largest == 0.0 || !largest.is_finite() {
        return ScaledSquares {
            sum: largest,
            residual: 0.0,
            scale: 1.0,
        };
    }

    // Keep only the exponent to scale by an exact power of two.
    let exponent = largest.to_bits() & f64::INFINITY.to_bits();
    let scale = f64::from_bits(exponent).max(f64::MIN_POSITIVE);
    let mut sum = 0.0;
    // Keep product errors separate from the larger addition errors.
    let mut addition_error = 0.0;
    let mut product_error = 0.0;
    for &value in stored_values(a) {
        let x = value / scale;
        let square = x * x;
        let (next, error) = add_with_error(sum, square);
        addition_error += error;
        product_error += x.mul_add(x, -square);
        sum = next;
    }
    // Keep the low bits of the correction until after rounding the sum.
    // They can decide which side of a midpoint the quotient lies on.
    let (sum, remainder) = add_with_error(sum, addition_error);
    let (correction, tail) = add_with_error(remainder, product_error);
    let (sum, residual) = add_with_error(sum, correction);
    ScaledSquares {
        sum,
        residual: residual + tail,
        scale,
    }
}

pub(super) fn eval_norm2(a: &Array) -> f64 {
    if let Some(value) = a.scalar_entry() {
        return value.abs();
    }
    let squares = scaled_squares(a);
    squares.scale * squares.sum.sqrt()
}

pub(super) fn eval_sum_squares(a: &Array) -> f64 {
    let squares = scaled_squares(a);
    squares.sum * squares.scale * squares.scale
}

pub(super) fn eval_elementwise(a: Array, f: impl Fn(f64) -> f64) -> Array {
    match a {
        Array::Scalar(v) => Array::Scalar(f(v)),
        Array::Dense(m) => Array::Dense(m.map(f)),
        a @ Array::Sparse(_) => Array::Dense(arr_to_dense(a).map(f)),
    }
}

pub(super) fn eval_maximum(arrays: Vec<(Array, Shape)>) -> crate::Result<Array> {
    if arrays.is_empty() {
        return Err(crate::CvxError::InvalidProblem(
            "maximum of empty list".into(),
        ));
    }
    let mut iter = broadcast_arrays(arrays)?.into_iter();
    let first = arr_to_dense(iter.next().unwrap());
    let result = iter.try_fold(first, |acc, a| {
        let m = arr_to_dense(a);
        if acc.nrows() != m.nrows() || acc.ncols() != m.ncols() {
            return Err(crate::CvxError::InvalidProblem(
                "Shape mismatch in maximum".into(),
            ));
        }
        Ok(acc.zip_map(&m, f64::max))
    })?;
    Ok(Array::Dense(result))
}

pub(super) fn eval_minimum(arrays: Vec<(Array, Shape)>) -> crate::Result<Array> {
    if arrays.is_empty() {
        return Err(crate::CvxError::InvalidProblem(
            "minimum of empty list".into(),
        ));
    }
    let mut iter = broadcast_arrays(arrays)?.into_iter();
    let first = arr_to_dense(iter.next().unwrap());
    let result = iter.try_fold(first, |acc, a| {
        let m = arr_to_dense(a);
        if acc.nrows() != m.nrows() || acc.ncols() != m.ncols() {
            return Err(crate::CvxError::InvalidProblem(
                "Shape mismatch in minimum".into(),
            ));
        }
        Ok(acc.zip_map(&m, f64::min))
    })?;
    Ok(Array::Dense(result))
}

pub(super) fn eval_quad_form(x: Array, p: Array) -> crate::Result<Array> {
    let x_shape = x.shape();
    let p_shape = p.shape();
    if x_shape.cols() != 1 || p_shape.rows() != p_shape.cols() || x_shape.rows() != p_shape.rows() {
        return Err(crate::CvxError::InvalidProblem(
            "Shape mismatch in quad_form".into(),
        ));
    }
    // x^T P x
    let xm = arr_to_dense(x);
    let pm = arr_to_dense(p);
    let result = (xm.transpose() * &pm * &xm)[(0, 0)];
    Ok(Array::Scalar(result))
}

pub(super) fn eval_quad_over_lin(x: Array, y: Array) -> crate::Result<Array> {
    let y_val = y.scalar_entry().ok_or_else(|| {
        crate::CvxError::InvalidProblem("quad_over_lin: denominator must be scalar".into())
    })?;
    let ScaledSquares {
        sum,
        scale,
        residual,
    } = scaled_squares(&x);
    // Apply the low bits and the division remainder in the same units.
    let denominator = y_val / scale / scale;
    if residual != 0.0 && denominator.is_normal() {
        let quotient = sum / denominator;
        if quotient.is_normal() {
            let remainder = (-quotient).mul_add(denominator, sum) + residual;
            return Ok(Array::Scalar(quotient + remainder / denominator));
        }
    }
    // Divide directly whenever the numerator is representable normally.
    // Otherwise distribute the scale to avoid overflow or underflow.
    let numerator = sum * scale * scale;
    let quotient = if numerator.is_normal() {
        numerator / y_val
    } else {
        (sum / (y_val / scale)) * scale
    };
    Ok(Array::Scalar(quotient))
}
