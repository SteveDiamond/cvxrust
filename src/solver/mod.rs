/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Solver interface for cvxrust.
//!
//! This module provides:
//! - Matrix stuffing to convert canonicalized problems to solver format
//! - Clarabel solver integration

mod clarabel;
mod solution;
mod stuffing;

pub use self::clarabel::Settings;
pub(crate) use self::clarabel::solve;
pub(crate) use solution::unpack_array;
pub use solution::{Solution, SolveStatus};
pub use stuffing::Cone;
pub(crate) use stuffing::{StuffedProblem, stuff_problem};
