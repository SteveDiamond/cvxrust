/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Solver-independent solution values and status.

use std::collections::HashMap;
use std::ops::Range;

use crate::expr::{Array, Evaluable, ExprId};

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
    /// Numerical difficulties.
    NumericalError,
    /// Solver stopped due to insufficient progress.
    InsufficientProgress,
    /// Solver stopped by a callback.
    CallbackTerminated,
    /// Solver has not run.
    Unsolved,
    /// Unknown status.
    Unknown,
}

/// Optimization outcome, including values when available.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Solution status.
    pub status: SolveStatus,
    /// Original objective evaluated at the returned iterate by [`crate::Problem`].
    /// Evaluation can produce `NaN` or infinity. Infeasible/unbounded minimization
    /// has value `+inf`/`-inf`; maximization reverses these signs.
    /// The low-level [`solve`](super::clarabel::solve) returns the canonical
    /// objective estimate, or `None` for solver failures.
    pub value: Option<f64>,
    /// Primal values for optimal (including reduced accuracy) and limit outcomes;
    /// otherwise `None`. At limits, primal and dual iterates need not be feasible
    /// or optimal.
    pub primal: Option<HashMap<ExprId, Array>>,
    /// Dual values in solver cone order, including implicit bounds, with the same
    /// availability as [`primal`](Self::primal).
    pub dual: Option<Vec<f64>>,
    /// Solver dual row ranges for explicit constraints in problem order.
    /// Set by `Problem::solve`; `None` for low-level `solve`, which uses raw row indices.
    pub constraint_rows: Option<Vec<Range<usize>>>,
    /// Solve time in seconds.
    pub solve_time: f64,
    /// Number of iterations.
    pub iterations: u32,
}

impl Solution {
    /// Borrow a stored variable value by ID.
    ///
    /// Returns `None` if there is no primal iterate or the variable is absent.
    /// Use [`Expr::value`](crate::expr::Expr::value) to evaluate an expression.
    pub fn get_value(&self, var_id: ExprId) -> Option<&Array> {
        self.primal.as_ref().and_then(|p| p.get(&var_id))
    }

    /// Get all dual variable values (Lagrange multipliers).
    ///
    /// Includes implicit variable bounds and auxiliary constraints, in solver order:
    /// 1. Zero cone (equality constraints)
    /// 2. NonNeg cone (inequality constraints)
    /// 3. SOC constraints
    /// 4. Exponential cone constraints (3 duals per cone)
    /// 5. Power cone constraints (3 duals per cone)
    ///
    /// Returns `None` when no dual values are available.
    ///
    /// # Example
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    ///
    /// let x = variable(2);
    /// let solution = Problem::minimize(sum(&x))
    ///     .constraint(x.ge(1.0))
    ///     .solve()?;
    ///
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let duals = solution.duals().unwrap();
    /// println!("Dual values: {duals:?}");
    /// # Ok(())
    /// # }
    /// ```
    pub fn duals(&self) -> Option<&[f64]> {
        self.dual.as_deref()
    }

    /// Get the dual value for a specific constraint by index.
    ///
    /// The constraint index corresponds to the order constraints were added to the problem.
    /// For vector or matrix constraints, returns the first component in column-major order.
    /// For SOC constraints, returns the component corresponding to `t`.
    /// Implicit bounds and auxiliary constraints do not count toward this index.
    /// Solutions from the low-level [`solve`](super::clarabel::solve) function use raw solver row indices.
    /// Returns `None` if no dual values are available, the constraint has no components,
    /// or the index is out of bounds.
    ///
    /// # Example
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    ///
    /// let x = variable(2);
    /// let solution = Problem::minimize(sum(&x))
    ///     .constraint(x.ge(1.0))
    ///     .solve()?;
    ///
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let dual_0 = solution.constraint_dual(0).unwrap();
    /// println!("Shadow price of first constraint: {dual_0}");
    /// # Ok(())
    /// # }
    /// ```
    pub fn constraint_dual(&self, idx: usize) -> Option<f64> {
        let dual = self.dual.as_ref()?;
        match &self.constraint_rows {
            Some(rows) => dual.get(rows.get(idx)?.clone())?.first().copied(),
            None => dual.get(idx).copied(),
        }
    }

    /// Check if the solution has dual values available.
    pub fn has_duals(&self) -> bool {
        self.dual.is_some()
    }
}

impl std::ops::Index<&crate::expr::Expr> for Solution {
    type Output = nalgebra::DMatrix<f64>;

    /// Get matrix/vector value for a variable using index operator.
    ///
    /// # Panics
    ///
    /// Panics if the expression is not a variable or has no stored dense
    /// matrix. For scalars, use `x.value(&solution)?.as_scalar()?`.
    ///
    /// # Example
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    ///
    /// let x = variable(5);
    /// let solution = Problem::minimize(sum(&x))
    ///     .constraint(x.ge(1.0))
    ///     .solve()?;
    ///
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let x_vals = &solution[&x];
    /// println!("x[0] = {}", x_vals[(0, 0)]);
    /// # Ok(())
    /// # }
    /// ```
    fn index(&self, var: &crate::expr::Expr) -> &nalgebra::DMatrix<f64> {
        let var_id = var.variable_id().expect("Expression is not a variable");
        match self.get_value(var_id).expect("Variable not in solution") {
            Array::Dense(m) => m,
            Array::Scalar(_) => {
                panic!("Variable is scalar, use x.value(&solution)?.as_scalar()?")
            }
            Array::Sparse(_) => unreachable!("Solution values are never sparse"),
        }
    }
}

impl Evaluable for Solution {
    fn get_variable_value(&self, id: ExprId) -> Option<&Array> {
        self.get_value(id)
    }
}
