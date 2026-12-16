/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Solver-independent solution values and status.

use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::DMatrix;

use crate::constraints::ConstraintId;
use crate::expr::{Array, Evaluable, ExprId, Shape};

/// Solution status from the solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveStatus {
    /// Optimal solution found.
    Optimal,
    /// Optimal solution found at reduced accuracy.
    OptimalInaccurate,
    /// Problem is infeasible.
    Infeasible,
    /// Problem is infeasible at reduced accuracy.
    InfeasibleInaccurate,
    /// Problem is unbounded.
    Unbounded,
    /// Problem is unbounded at reduced accuracy.
    UnboundedInaccurate,
    /// Iteration limit reached.
    MaxIterations,
    /// Time limit reached.
    MaxTime,
}

/// Optimization outcome, including values when available.
///
/// Optimal and limit outcomes carry primal and dual iterates. At an iteration
/// or time limit the iterates may be infeasible or suboptimal. Infeasible and
/// unbounded outcomes have no iterates.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Optimization outcome.
    pub status: SolveStatus,
    /// Original objective evaluated at the returned iterate, possibly `NaN` or
    /// infinite. Infeasible and unbounded minimization have values `+inf` and
    /// `-inf`, respectively. Maximization reverses these signs.
    pub value: Option<f64>,
    /// Solve time in seconds.
    pub solve_time: f64,
    /// Number of iterations.
    pub iterations: u32,
    pub(crate) primal: Option<HashMap<ExprId, Array>>,
    pub(crate) dual: HashMap<ConstraintId, Array>,
    pub(crate) raw_dual: Option<Vec<f64>>,
    pub(crate) compilation: Option<Arc<()>>,
}

impl Solution {
    /// Borrow the value of an original decision variable by ID.
    ///
    /// Returns `None` if there is no iterate or the ID does not identify a
    /// variable in the problem. Use [`Expr::value`](crate::Expr::value) to
    /// evaluate an expression.
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    /// let x = variable(5);
    /// let solution = Problem::minimize(sum(&x)).subject_to([x.ge(1.0)]).solve()?;
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let value = solution.primal(x.id()).unwrap();
    /// println!("x[0] = {}", value[(0, 0)]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn primal(&self, id: ExprId) -> Option<&Array> {
        self.primal.as_ref()?.get(&id)
    }

    /// Borrow the full dual value of an explicit constraint by ID.
    ///
    /// Equality and inequality multipliers follow the constraint shape.
    /// A second-order cone returns the leading scalar followed by all
    /// entries of the vector argument in column-major order.
    ///
    /// Returns `None` if there is no iterate or the ID is missing or ambiguous.
    /// For repeated constraints, use the individual IDs from
    /// [`Problem::constraints`](crate::Problem::constraints).
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    /// let x = variable(2);
    /// let lower = x.ge(1.0);
    /// let solution = Problem::minimize(sum(&x)).subject_to([lower.clone()]).solve()?;
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let multipliers = solution.dual(lower.id()).unwrap();
    /// println!("Multipliers = {multipliers:?}");
    /// # Ok(())
    /// # }
    /// ```
    pub fn dual(&self, id: ConstraintId) -> Option<&Array> {
        self.dual.get(&id)
    }
}

impl Evaluable for Solution {
    fn primal(&self, id: ExprId) -> Option<&Array> {
        self.primal(id)
    }
}

/// Recover a shaped variable or multiplier from column-major solver entries.
pub(crate) fn unpack_array(values: &[f64], shape: &Shape) -> Array {
    if shape.is_scalar() {
        Array::Scalar(values[0])
    } else {
        Array::Dense(DMatrix::from_column_slice(
            shape.rows(),
            shape.cols(),
            values,
        ))
    }
}
