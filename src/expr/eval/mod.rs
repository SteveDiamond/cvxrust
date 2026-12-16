/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Evaluate expressions with [`Expr::value`] using a [`crate::Solution`] or a
//! custom [`Evaluable`] context.

use super::expression::{Array, Expr, ExprId};
use super::shape::Shape;

mod affine;
mod broadcast;
mod constant;
mod nonlinear;
mod structural;

#[cfg(test)]
mod tests;

use affine::{eval_add, eval_cumsum, eval_matmul, eval_mul, eval_neg, eval_sum, eval_trace};
pub(crate) use constant::{ConstantEvaluation, evaluate_constant};
use nonlinear::{
    eval_elementwise, eval_maximum, eval_minimum, eval_norm1, eval_norm2, eval_norminf,
    eval_quad_form, eval_quad_over_lin, eval_sum_squares,
};
use structural::{
    eval_diag, eval_hstack, eval_index, eval_promote, eval_reshape, eval_transpose, eval_vstack,
};

/// Supplies variable values to [`Expr::value`].
///
/// [`crate::Solution`] implements this trait. A custom context can supply
/// values without solving a problem. Store vectors as column matrices.
pub trait Evaluable {
    /// Borrow the value of a variable, or return `None` if it is unavailable.
    fn get_variable_value(&self, id: ExprId) -> Option<&Array>;
}

// A vector of length n and an n x 1 matrix have the same storage dimensions.
fn check_shape(array: &Array, expected: &Shape) -> crate::Result<()> {
    expected.validate_rank()?;
    let dimensions = match array {
        Array::Scalar(_) => (1, 1),
        Array::Dense(m) => m.shape(),
        Array::Sparse(m) => (m.nrows(), m.ncols()),
    };
    if dimensions != (expected.rows(), expected.cols()) {
        return Err(crate::CvxError::InvalidProblem(format!(
            "Evaluated shape {} does not match expression shape {expected}",
            array.shape()
        )));
    }
    Ok(())
}

// Keep operand and shape temporaries out of the recursive dispatcher's stack frame.
fn eval_binary(
    a: &Expr,
    b: &Expr,
    mut evaluate: impl FnMut(&Expr) -> crate::Result<Array>,
    op: impl FnOnce(Array, &Shape, Array, &Shape) -> crate::Result<Array>,
) -> crate::Result<Array> {
    let av = evaluate(a)?;
    let bv = evaluate(b)?;
    op(av, &a.try_shape()?, bv, &b.try_shape()?)
}

impl Expr {
    /// Evaluate this expression at the variable values in `ctx`.
    ///
    /// The result is an owned [`Array`]. Use [`Array::as_scalar`] to extract
    /// a single entry. Constants require no variable values. With a
    /// [`crate::Solution`], check its status before treating the returned
    /// iterate as optimal. Numerical results can include NaN and infinity.
    ///
    /// # Errors
    ///
    /// Returns an error if a required variable is missing or has a value with
    /// the wrong dimensions. Variables, promotions, and reshapes support at
    /// most two axes. Operations can also return errors during evaluation.
    ///
    /// # Example
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    /// let x = variable(2);
    /// let solution = Problem::minimize(sum(&x))
    ///     .constraint(x.eq(constant_vec(vec![3.0, 4.0])))
    ///     .solve()?;
    ///
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let point = x.value(&solution)?;
    /// let length = norm2(&x).value(&solution)?.as_scalar()?;
    /// println!("x = {point:?}, norm = {length}");
    /// # Ok(())
    /// # }
    /// ```
    pub fn value<E: Evaluable>(&self, ctx: &E) -> crate::Result<Array> {
        if let Expr::Variable(v) = self {
            let value = ctx.get_variable_value(v.id).ok_or_else(|| {
                let name = v.name.clone().unwrap_or_else(|| v.id.raw().to_string());
                crate::CvxError::InvalidProblem(format!("Missing value for variable {name}"))
            })?;
            check_shape(value, &v.shape)?;
            return Ok(value.clone());
        }
        self.eval_with(|child| child.value(ctx))
    }

    /// Evaluate one node using the supplied operand values.
    pub(crate) fn eval_with(
        &self,
        mut evaluate: impl FnMut(&Expr) -> crate::Result<Array>,
    ) -> crate::Result<Array> {
        match self {
            Expr::Variable(_) => evaluate(self),
            Expr::Constant(c) => Ok(c.value.clone()),

            Expr::Add(a, b) => eval_binary(a, b, evaluate, eval_add),
            Expr::Neg(a) => evaluate(a).map(eval_neg),
            Expr::Mul(a, b) => eval_binary(a, b, evaluate, eval_mul),
            Expr::Promote(a, shape) => evaluate(a).and_then(|v| eval_promote(v, shape)),
            Expr::Sum(a, axis) => {
                if axis.is_some() {
                    self.try_shape()?;
                }
                evaluate(a).and_then(|v| eval_sum(v, *axis))
            }
            Expr::Reshape(a, shape) => evaluate(a).and_then(|v| eval_reshape(v, shape)),
            Expr::Index(a, spec) => evaluate(a).and_then(|v| eval_index(v, &a.try_shape()?, spec)),
            Expr::VStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(|e| evaluate(e)).collect();
                arrs.and_then(eval_vstack)
            }
            Expr::HStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(|e| evaluate(e)).collect();
                arrs.and_then(eval_hstack)
            }
            Expr::Transpose(a) => evaluate(a).map(eval_transpose),
            Expr::Trace(a) => evaluate(a).map(eval_trace),
            Expr::MatMul(a, b) => eval_binary(a, b, evaluate, eval_matmul),
            Expr::Norm1(a) => evaluate(a).map(|v| Array::Scalar(eval_norm1(&v))),
            Expr::Norm2(a) => evaluate(a).map(|v| Array::Scalar(eval_norm2(&v))),
            Expr::NormInf(a) => evaluate(a).map(|v| Array::Scalar(eval_norminf(&v))),
            Expr::Abs(a) => evaluate(a).map(|v| eval_elementwise(v, f64::abs)),
            Expr::Pos(a) => evaluate(a).map(|v| eval_elementwise(v, |x| x.max(0.0))),
            Expr::NegPart(a) => evaluate(a).map(|v| eval_elementwise(v, |x| (-x).max(0.0))),
            Expr::Maximum(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs
                    .iter()
                    .map(|e| Ok((evaluate(e)?, e.try_shape()?)))
                    .collect();
                arrs.and_then(eval_maximum)
            }
            Expr::Minimum(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs
                    .iter()
                    .map(|e| Ok((evaluate(e)?, e.try_shape()?)))
                    .collect();
                arrs.and_then(eval_minimum)
            }
            Expr::QuadForm(x, p) => eval_quad_form(evaluate(x)?, evaluate(p)?),
            Expr::SumSquares(a) => evaluate(a).map(|v| Array::Scalar(eval_sum_squares(&v))),
            Expr::QuadOverLin(x, y) => eval_quad_over_lin(evaluate(x)?, evaluate(y)?),
            Expr::Exp(a) => evaluate(a).map(|v| eval_elementwise(v, f64::exp)),
            Expr::Log(a) => evaluate(a).map(|v| eval_elementwise(v, f64::ln)),
            Expr::Entropy(a) => evaluate(a)
                .map(|v| eval_elementwise(v, |x| if x <= 0.0 { 0.0 } else { -x * x.ln() })),
            Expr::Power(a, p) => evaluate(a).map(|v| eval_elementwise(v, |x| x.powf(*p))),
            Expr::Cumsum(a, axis) => evaluate(a).and_then(|v| eval_cumsum(v, *axis)),
            Expr::Diag(a) => evaluate(a).and_then(|v| eval_diag(v, &a.try_shape()?)),
        }
    }
}
