/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Evaluate expressions with [`Expr::value`] using a [`crate::Solution`] or a
//! custom [`Evaluable`] context.

use super::{Array, Expr, ExprId, ExprKind, Shape};

mod affine;
mod broadcast;
mod constant;
mod nonlinear;
mod structural;

#[cfg(test)]
mod tests;

use affine::{eval_add, eval_cumsum, eval_matmul, eval_mul, eval_neg, eval_sum, eval_trace};
pub(crate) use constant::{
    ConstantEvaluation, evaluate_constant, evaluate_for_canonicalization, sparse_reduction_input,
};
use nonlinear::{
    eval_elementwise, eval_induced_norm, eval_maximum, eval_minimum, eval_norm1, eval_norm2,
    eval_norminf, eval_quad_form, eval_quad_over_lin, eval_sum_squares,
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
    fn primal(&self, id: ExprId) -> Option<&Array>;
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

// Keep arithmetic chains off the call stack without regrouping operations.
fn eval_arithmetic<E: Evaluable>(mut expr: &Expr, ctx: &E) -> crate::Result<Array> {
    type Binary = fn(Array, &Shape, Array, &Shape) -> crate::Result<Array>;
    enum Pending<'a> {
        Right(&'a Expr, Binary),
        Combine(Array, Shape, Binary),
        Neg,
    }

    let mut pending = Vec::new();
    'visit: loop {
        match expr.kind() {
            ExprKind::Add(left, right) => {
                pending.push(Pending::Right(right, eval_add));
                expr = left;
                continue;
            }
            ExprKind::Mul(left, right) => {
                pending.push(Pending::Right(right, eval_mul));
                expr = left;
                continue;
            }
            ExprKind::Neg(child) => {
                pending.push(Pending::Neg);
                expr = child;
                continue;
            }
            _ => {}
        }
        let mut value = expr.value(ctx)?;
        let mut shape = expr.try_shape()?;
        if matches!(value, Array::Sparse(_)) {
            shape.validate_storage()?;
        }
        while let Some(step) = pending.pop() {
            match step {
                Pending::Right(right, op) => {
                    pending.push(Pending::Combine(value, shape, op));
                    expr = right;
                    continue 'visit;
                }
                Pending::Combine(left, left_shape, op) => {
                    value = op(left, &left_shape, value, &shape)?;
                    shape = left_shape.try_broadcast(&shape)?;
                }
                Pending::Neg => value = eval_neg(value),
            }
        }
        return Ok(value);
    }
}

impl Expr {
    // Check operations whose dense result can be larger than any input.
    // Do this before evaluating operands that may themselves need converting.
    pub(crate) fn validate_result_storage(&self) -> crate::Result<()> {
        match self.kind() {
            ExprKind::MatMul(..) => self.try_evaluation_shape().map(drop),
            ExprKind::Sum(_, Some(_))
            | ExprKind::VStack(_)
            | ExprKind::HStack(_)
            | ExprKind::Diag(_) => self.try_evaluation_shape()?.validate_storage(),
            _ => Ok(()),
        }
    }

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
    ///     .subject_to([x.eq(constant(vec![3.0, 4.0]))])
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
        if let ExprKind::Variable(v) = self.kind() {
            let value = ctx.primal(self.id()).ok_or_else(|| {
                let name = v
                    .name
                    .clone()
                    .unwrap_or_else(|| self.id().raw().to_string());
                crate::CvxError::InvalidProblem(format!("Missing value for variable {name}"))
            })?;
            check_shape(value, &v.shape)?;
            return Ok(value.clone());
        }
        if matches!(
            self.kind(),
            ExprKind::Add(..) | ExprKind::Mul(..) | ExprKind::Neg(_)
        ) {
            return eval_arithmetic(self, ctx);
        }
        self.validate_result_storage()?;
        self.eval_with(|child| child.value(ctx))
    }

    /// Evaluate one node using the supplied operand values.
    pub(crate) fn eval_with(
        &self,
        mut evaluate: impl FnMut(&Expr) -> crate::Result<Array>,
    ) -> crate::Result<Array> {
        let check_operand = |value: Array| {
            // A slice or axis sum can hide an oversized input behind a small result.
            if matches!(value, Array::Sparse(_)) && constant::reduction_input(self).is_none() {
                value.shape().validate_storage()?;
            }
            Ok(value)
        };
        let mut evaluate = |operand: &Expr| evaluate(operand).and_then(check_operand);
        match self.kind() {
            ExprKind::Variable(_) => evaluate(self),
            ExprKind::Constant(c) => Ok(c.value.clone()),

            ExprKind::Add(a, b) => eval_binary(a, b, evaluate, eval_add),
            ExprKind::Neg(a) => evaluate(a).map(eval_neg),
            ExprKind::Mul(a, b) => eval_binary(a, b, evaluate, eval_mul),
            ExprKind::Promote(a, shape) => evaluate(a).and_then(|v| eval_promote(v, shape)),
            ExprKind::Sum(a, axis) => evaluate(a).and_then(|v| eval_sum(v, *axis)),
            ExprKind::Reshape(a, shape) => evaluate(a).and_then(|v| eval_reshape(v, shape)),
            ExprKind::Index(a, spec) => {
                evaluate(a).and_then(|v| eval_index(v, &a.try_shape()?, spec))
            }
            ExprKind::VStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(&mut evaluate).collect();
                arrs.and_then(eval_vstack)
            }
            ExprKind::HStack(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs.iter().map(&mut evaluate).collect();
                arrs.and_then(eval_hstack)
            }
            ExprKind::Transpose(a) => evaluate(a).map(eval_transpose),
            ExprKind::Trace(a) => evaluate(a).map(eval_trace),
            ExprKind::MatMul(a, b) => eval_binary(a, b, evaluate, eval_matmul),
            ExprKind::Norm1(a) => evaluate(a).map(|v| Array::Scalar(eval_norm1(&v))),
            ExprKind::Norm2(a) => evaluate(a).map(|v| Array::Scalar(eval_norm2(&v))),
            ExprKind::NormInf(a) => evaluate(a).map(|v| Array::Scalar(eval_norminf(&v))),
            ExprKind::InducedNorm(a, order) => {
                evaluate(a).map(|v| Array::Scalar(eval_induced_norm(&v, *order)))
            }
            ExprKind::Abs(a) => evaluate(a).map(|v| eval_elementwise(v, f64::abs)),
            ExprKind::Pos(a) => evaluate(a).map(|v| eval_elementwise(v, |x| x.max(0.0))),
            ExprKind::NegPart(a) => evaluate(a).map(|v| eval_elementwise(v, |x| (-x).max(0.0))),
            ExprKind::Maximum(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs
                    .iter()
                    .map(|e| Ok((evaluate(e)?, e.try_shape()?)))
                    .collect();
                arrs.and_then(eval_maximum)
            }
            ExprKind::Minimum(exprs) => {
                let arrs: crate::Result<Vec<_>> = exprs
                    .iter()
                    .map(|e| Ok((evaluate(e)?, e.try_shape()?)))
                    .collect();
                arrs.and_then(eval_minimum)
            }
            ExprKind::QuadForm(x, p) => eval_quad_form(evaluate(x)?, evaluate(p)?),
            ExprKind::SumSquares(a) => evaluate(a).map(|v| Array::Scalar(eval_sum_squares(&v))),
            ExprKind::QuadOverLin(x, y) => eval_quad_over_lin(evaluate(x)?, evaluate(y)?),
            ExprKind::Exp(a) => evaluate(a).map(|v| eval_elementwise(v, f64::exp)),
            ExprKind::Log(a) => evaluate(a).map(|v| eval_elementwise(v, f64::ln)),
            ExprKind::Entropy(a) => evaluate(a)
                .map(|v| eval_elementwise(v, |x| if x <= 0.0 { 0.0 } else { -x * x.ln() })),
            ExprKind::Power(a, p) => evaluate(a).map(|v| eval_elementwise(v, |x| x.powf(*p))),
            ExprKind::Cumsum(a, axis) => evaluate(a).and_then(|v| eval_cumsum(v, *axis)),
            ExprKind::Diag(a) => evaluate(a).and_then(|v| eval_diag(v, &a.try_shape()?)),
        }
    }
}
