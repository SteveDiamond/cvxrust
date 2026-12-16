/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! # cvxrust
//!
//! A Rust implementation of Disciplined Convex Programming (DCP).
//!
//! cvxrust provides a domain-specific language for specifying convex optimization
//! problems in Rust, with automatic verification of convexity rules and efficient
//! solving via the Clarabel solver.
//!
//! ## Quick Start
//!
//! Use [`Expr::value`] to evaluate a variable or a compound
//! expression at a solution. [`Array::as_scalar`] extracts
//! the number from a result with exactly one entry.
//!
//! ```
//! use cvxrust::prelude::*;
//! # fn main() -> Result<()> {
//!
//! // Minimize ||x||_2 subject to sum(x) = 1, x >= 0.
//! let x = variable(5);
//! let solution = Problem::minimize(norm2(&x))
//!     .subject_to([sum(&x).eq(1.0), x.ge(0.0)])
//!     .solve()?;
//!
//! assert_eq!(solution.status, SolveStatus::Optimal);
//! let point = x.value(&solution)?;
//! let total = sum(&x).value(&solution)?.as_scalar()?;
//! println!("x = {point:?}, sum(x) = {total}");
//! # Ok(())
//! # }
//! ```
//!
//! ## DCP Rules
//!
//! cvxrust enforces [Disciplined Convex Programming](https://dcp.stanford.edu/) rules:
//!
//! - **Objective:** `minimize(convex)` or `maximize(concave)`
//! - **Constraints:** `convex <= concave`, `concave >= convex`, `affine == affine`
//!
//! Operators `+`, `-`, `*`, and `/` act elementwise with broadcasting.
//! Use [`matmul`] for matrix multiplication.
//!
//! DCP multiplication (`*` or `matmul`) requires a constant operand. Nonnegative
//! weights preserve convexity and concavity; nonpositive weights reverse them.
//! Mixed-sign weights require an affine operand. Zero weights retain domain
//! restrictions and do not make non-DCP operands valid. Finite constant
//! subexpressions are evaluated with their nonlinear domains checked.
//!
//! Division follows the same sign rules. Divisors may contain only constants,
//! arithmetic, and shape operations, without variables or nonlinear atoms.
//! Entries must be finite and nonzero, with finite reciprocals; invalid divisors
//! or incompatible shapes panic at construction.
//!
//! ## Supported Atoms
//!
//! ### Affine (both convex and concave)
//! - Elementwise: `+`, `-`, `*`, `/`
//! - Aggregation: `sum`, `sum_axis`, `cumsum`, `cumsum_axis`, `trace`
//! - Structural: `reshape`, `transpose`, `vstack`, `hstack`
//! - Linear algebra: `matmul`, `dot`
//! - Broadcasting: `promote`
//!
//! ### Convex
//! - Norms: `norm`, `norm1`, `norm2`, `norm_inf`, `norm_fro`
//! - Element-wise: `abs`, `pos`, `neg_part`
//! - Aggregation: `maximum`, `sum_squares`
//! - Quadratic: `quad_form` (with PSD matrix), `quad_over_lin`
//!
//! ### Concave
//! - Aggregation: `minimum`
//! - Quadratic: `quad_form` (with NSD matrix)
//!
//! ## Architecture
//!
//! - **Expressions** share immutable subexpressions
//! - **DCP verification** via curvature and sign tracking
//! - **Canonicalization** transforms to affine + cone constraints
//! - **Native QP** for quadratic objectives (not SOCP reformulation)
//! - **Clarabel solver** for LP, QP, and SOCP problems

mod atoms;
mod canon;
mod constraints;
mod dcp;
mod error;
mod expr;
mod problem;
mod solver;
mod sparse;

#[cfg(test)]
mod internal_tests;

pub use atoms::{
    abs, cumsum, cumsum_axis, diag, dot, entropy, exp, flatten, hstack, index, index_col, log,
    matmul, maximum, minimum, neg_part, norm, norm_fro, norm_inf, norm1, norm2, pos, power,
    promote, quad_form, quad_over_lin, reshape, select, slice, slice_cols, sqrt, sum, sum_axis,
    sum_squares, trace, transpose, vstack,
};
pub use constraints::{Constraint, ConstraintId};
pub use dcp::{Curvature, Sign};
pub use error::{CvxError, Result, SolverFailure};
pub use expr::{
    Array, AxisIndex, ConstantInput, Evaluable, Expr, ExprId, Shape, VariableBuilder, constant,
    eye, ones, variable, zeros,
};
pub use problem::{CompiledProblem, Cone, Objective, Problem};
pub use solver::{Settings, Solution, SolveStatus};

/// Common imports for modeling and solving problems.
pub mod prelude {
    pub use crate::{
        Array, AxisIndex, Constraint, ConstraintId, Curvature, CvxError, Evaluable, Expr, ExprId,
        Objective, Problem, Result, Settings, Shape, Sign, Solution, SolveStatus, VariableBuilder,
        abs, constant, constraint, cumsum, cumsum_axis, diag, dot, entropy, exp, eye, flatten,
        hstack, index, index_col, log, matmul, maximum, minimum, neg_part, norm, norm_fro,
        norm_inf, norm1, norm2, ones, pos, power, promote, quad_form, quad_over_lin, reshape,
        select, slice, slice_cols, sqrt, sum, sum_axis, sum_squares, trace, transpose, variable,
        vstack, zeros,
    };
}
