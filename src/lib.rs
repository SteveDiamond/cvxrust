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
//! Use [`Expr::value`](expr::Expr::value) to evaluate a variable or a compound
//! expression at a solution. [`Array::as_scalar`](expr::Array::as_scalar) extracts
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
//! if solution.status == SolveStatus::Optimal {
//!     let point = x.value(&solution)?;
//!     let total = sum(&x).value(&solution)?.as_scalar()?;
//!     println!("x = {point:?}, sum(x) = {total}");
//! }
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
//! Use [`atoms::matmul`] for matrix multiplication.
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
//! - Norms: `norm1`, `norm2`, `norm_inf`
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
//! - **Expression trees** built using the `Expr` enum with `Arc` sharing
//! - **DCP verification** via curvature and sign tracking
//! - **Canonicalization** transforms to affine + cone constraints
//! - **Native QP** for quadratic objectives (not SOCP reformulation)
//! - **Clarabel solver** for LP, QP, and SOCP problems

pub mod atoms;
pub mod canon;
pub mod constraints;
pub mod dcp;
pub mod error;
pub mod expr;
pub mod problem;
pub mod solver;
pub mod sparse;

/// Prelude module for convenient imports.
///
/// ```ignore
/// use cvxrust::prelude::*;
/// ```
pub mod prelude {
    // Expression types
    pub use crate::expr::{
        Array, AxisIndex, Evaluable, Expr, ExprId, IntoConstant, Shape, VariableBuilder,
        VariableExt, constant, constant_dmatrix, constant_matrix, constant_sparse, constant_vec,
        eye, ones, variable, zeros,
    };

    // Atoms
    pub use crate::atoms::{
        abs, cumsum, cumsum_axis, diag, dot, entropy, exp, flatten, hstack, indexc, log, matmul,
        max2, maximum, min2, minimum, neg_part, norm, norm_inf, norm1, norm2, pos, power, promote,
        quad_form, quad_over_lin, reshape, select, slicec, sqrt, sum, sum_axis, sum_squares, trace,
        transpose, try_norm, vstack,
    };

    // Constraints
    pub use crate::constraint;
    pub use crate::constraints::{Constraint, ConstraintExt};

    // DCP
    pub use crate::dcp::{Curvature, Sign};

    // Problem
    pub use crate::problem::{Objective, Problem, ProblemBuilder};

    // Solver
    pub use crate::solver::{Settings, Solution, SolveStatus};

    // Errors
    pub use crate::error::{CvxError, Result};
}

// Re-export main types at crate root
pub use error::{CvxError, Result};
pub use problem::Problem;
pub use solver::{Solution, SolveStatus};
