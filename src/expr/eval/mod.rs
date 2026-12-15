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

            Expr::Add(a, b) => {
                let av = evaluate(a)?;
                let bv = evaluate(b)?;
                eval_add(av, &a.try_shape()?, bv, &b.try_shape()?)
            }
            Expr::Neg(a) => Ok(eval_neg(evaluate(a)?)),
            Expr::Mul(a, b) => {
                let av = evaluate(a)?;
                let bv = evaluate(b)?;
                eval_mul(av, &a.try_shape()?, bv, &b.try_shape()?)
            }
            Expr::Promote(a, shape) => eval_promote(evaluate(a)?, shape),
            Expr::Sum(a, axis) => {
                if axis.is_some() {
                    self.try_shape()?;
                }
                eval_sum(evaluate(a)?, *axis)
            }
            Expr::Reshape(a, shape) => eval_reshape(evaluate(a)?, shape),
            Expr::Index(a, spec) => eval_index(evaluate(a)?, &a.try_shape()?, spec),
            Expr::VStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(|e| evaluate(e)).collect();
                eval_vstack(arrs?)
            }
            Expr::HStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(|e| evaluate(e)).collect();
                eval_hstack(arrs?)
            }
            Expr::Transpose(a) => Ok(eval_transpose(evaluate(a)?)),
            Expr::Trace(a) => Ok(eval_trace(evaluate(a)?)),
            Expr::MatMul(a, b) => {
                let av = evaluate(a)?;
                let bv = evaluate(b)?;
                eval_matmul(av, &a.try_shape()?, bv, &b.try_shape()?)
            }
            Expr::Norm1(a) => Ok(Array::Scalar(eval_norm1(&evaluate(a)?))),
            Expr::Norm2(a) => Ok(Array::Scalar(eval_norm2(&evaluate(a)?))),
            Expr::NormInf(a) => Ok(Array::Scalar(eval_norminf(&evaluate(a)?))),
            Expr::Abs(a) => Ok(eval_elementwise(evaluate(a)?, f64::abs)),
            Expr::Pos(a) => Ok(eval_elementwise(evaluate(a)?, |x| x.max(0.0))),
            Expr::NegPart(a) => Ok(eval_elementwise(evaluate(a)?, |x| (-x).max(0.0))),
            Expr::Maximum(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs
                    .iter()
                    .map(|e| Ok((evaluate(e)?, e.try_shape()?)))
                    .collect();
                eval_maximum(arrs?)
            }
            Expr::Minimum(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs
                    .iter()
                    .map(|e| Ok((evaluate(e)?, e.try_shape()?)))
                    .collect();
                eval_minimum(arrs?)
            }
            Expr::QuadForm(x, p) => {
                let xv = evaluate(x)?;
                let pv = evaluate(p)?;
                eval_quad_form(xv, pv)
            }
            Expr::SumSquares(a) => Ok(Array::Scalar(eval_sum_squares(&evaluate(a)?))),
            Expr::QuadOverLin(x, y) => {
                let xv = evaluate(x)?;
                let yv = evaluate(y)?;
                eval_quad_over_lin(xv, yv)
            }
            Expr::Exp(a) => Ok(eval_elementwise(evaluate(a)?, f64::exp)),
            Expr::Log(a) => Ok(eval_elementwise(evaluate(a)?, f64::ln)),
            Expr::Entropy(a) => Ok(eval_elementwise(evaluate(a)?, |x| {
                if x <= 0.0 { 0.0 } else { -x * x.ln() }
            })),
            Expr::Power(a, p) => {
                let p = *p;
                Ok(eval_elementwise(evaluate(a)?, move |x| x.powf(p)))
            }
            Expr::Cumsum(a, axis) => eval_cumsum(evaluate(a)?, *axis),
            Expr::Diag(a) => eval_diag(evaluate(a)?, &a.try_shape()?),
        }
    }
}
