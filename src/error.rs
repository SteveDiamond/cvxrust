/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Error types for cvxrust.

use thiserror::Error;

/// Reason the solver stopped without a usable optimization outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SolverFailure {
    /// Numerical difficulties during optimization.
    #[error("numerical difficulties (NumericalError)")]
    NumericalError,
    /// The solver could not make sufficient progress.
    #[error("insufficient progress (InsufficientProgress)")]
    InsufficientProgress,
    /// A callback stopped the solver.
    #[error("stopped by a callback (CallbackTerminated)")]
    CallbackTerminated,
    /// The solver has not run.
    #[error("the solver has not run (Unsolved)")]
    Unsolved,
    /// The termination reason is unknown.
    #[error("Unknown solver status")]
    Unknown,
}

/// Error type for cvxrust operations.
#[derive(Debug, Error)]
pub enum CvxError {
    /// Problem is not DCP-compliant.
    #[error("Problem is not DCP: {0}")]
    NotDcp(String),

    /// Invalid settings or solver setup error.
    #[error("Solver error: {0}")]
    SolverError(String),

    /// Solver termination without a usable outcome.
    #[error("Solver terminated: {0}")]
    SolverTerminated(#[from] SolverFailure),

    /// Shape mismatch.
    #[error("Shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: String, got: String },

    /// Invalid problem specification.
    #[error("Invalid problem: {0}")]
    InvalidProblem(String),
}

/// Result type for cvxrust operations.
pub type Result<T> = std::result::Result<T, CvxError>;
