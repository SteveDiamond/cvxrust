/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Immutable expressions and their numerical values.

mod array;
mod constant;
pub(crate) mod eval;
mod expression;
mod indexing;
mod operators;
pub(crate) mod power;
pub(crate) mod semidefinite;
mod shape;
mod traversal;
mod variable;

pub use array::Array;
pub(crate) use array::symmetric_part;
pub use constant::{ConstantInput, constant, eye, ones, zeros};
pub use eval::Evaluable;
pub use expression::{Expr, ExprId};
pub(crate) use expression::{ExprKind, InducedNorm};
pub use indexing::AxisIndex;
pub(crate) use indexing::IndexSpec;
pub use shape::Shape;
pub use variable::{VariableBuilder, variable};
