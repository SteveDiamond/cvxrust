/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Constraint types for optimization problems.

mod constraint;

pub(crate) use constraint::ConstraintKind;
pub use constraint::{Constraint, ConstraintId};
