/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Numerical evaluation of nonlinear atoms.

use super::Array;
use super::affine::arr_to_dense;
use super::broadcast::broadcast_arrays;
use crate::expr::Shape;

pub(super) fn eval_norm1(a: &Array) -> f64 {
    match a {
        Array::Scalar(v) => v.abs(),
        Array::Dense(m) => m.iter().map(|x| x.abs()).sum(),
        Array::Sparse(m) => m.values().iter().map(|x| x.abs()).sum(),
    }
}

// Return the sum of (x_i / scale)^2 and the scale separately so that a
// quotient can apply its denominator before restoring the original scale.
fn scaled_squares(a: &Array) -> (f64, f64) {
    let values = match a {
        Array::Scalar(v) => std::slice::from_ref(v),
        Array::Dense(m) => m.as_slice(),
        Array::Sparse(m) => m.values(),
    };

    let mut largest = 0.0_f64;
    for &value in values {
        if value.is_nan() {
            return (f64::NAN, 1.0);
        }
        largest = largest.max(value.abs());
    }
    if largest == 0.0 || largest.is_infinite() {
        return (largest, 1.0);
    }

    // Keep only the exponent to scale by an exact power of two.
    let exponent = largest.to_bits() & f64::INFINITY.to_bits();
    let scale = f64::from_bits(exponent).max(f64::MIN_POSITIVE);
    let mut sum = 0.0;
    let mut correction = 0.0;
    for &value in values {
        let x = value / scale;
        let square = x * x;
        let next = sum + square;
        // Recover roundoff from both the addition and the multiplication.
        let error = if sum >= square {
            (sum - next) + square
        } else {
            (square - next) + sum
        };
        correction += error + x.mul_add(x, -square);
        sum = next;
    }
    (sum + correction, scale)
}

pub(super) fn eval_norm2(a: &Array) -> f64 {
    if let Some(value) = a.scalar_entry() {
        return value.abs();
    }
    let (sum, scale) = scaled_squares(a);
    scale * sum.sqrt()
}

pub(super) fn eval_sum_squares(a: &Array) -> f64 {
    let (sum, scale) = scaled_squares(a);
    sum * scale * scale
}

pub(super) fn eval_norminf(a: &Array) -> f64 {
    if let Some(value) = a.scalar_entry() {
        return value.abs();
    }
    match a {
        Array::Scalar(v) => v.abs(),
        Array::Dense(m) => m.iter().map(|x| x.abs()).fold(0.0_f64, f64::max),
        Array::Sparse(m) => m.values().iter().map(|x| x.abs()).fold(0.0_f64, f64::max),
    }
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
    let (sum, scale) = scaled_squares(&x);
    // Divide before restoring both factors unless scaling a large finite
    // denominator overflows. In that case the unscaled squares are small.
    let denominator = y_val / scale;
    let quotient = if denominator.is_infinite() && y_val.is_finite() {
        sum * scale * scale / y_val
    } else {
        (sum / denominator) * scale
    };
    Ok(Array::Scalar(quotient))
}
