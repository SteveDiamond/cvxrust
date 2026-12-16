/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Clarabel solver integration.
//!
//! This module provides the interface to the Clarabel conic solver.

use std::collections::HashMap;

use clarabel::algebra::CscMatrix as ClarabelCsc;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolution, DefaultSolver, IPSolver, SolverStatus, SupportedConeT,
};

use super::solution::{Solution, SolveStatus, unpack_array};
use super::stuffing::{Cone, StuffedProblem, VariableMap};
use crate::error::{CvxError, Result, SolverFailure};
use crate::expr::{Array, ExprId};

fn solve_status(status: SolverStatus) -> Result<SolveStatus> {
    Ok(match status {
        SolverStatus::Solved => SolveStatus::Optimal,
        SolverStatus::AlmostSolved => SolveStatus::OptimalInaccurate,
        SolverStatus::PrimalInfeasible => SolveStatus::Infeasible,
        SolverStatus::AlmostPrimalInfeasible => SolveStatus::InfeasibleInaccurate,
        SolverStatus::DualInfeasible => SolveStatus::Unbounded,
        SolverStatus::AlmostDualInfeasible => SolveStatus::UnboundedInaccurate,
        SolverStatus::MaxIterations => SolveStatus::MaxIterations,
        SolverStatus::MaxTime => SolveStatus::MaxTime,
        SolverStatus::NumericalError => return Err(SolverFailure::NumericalError.into()),
        SolverStatus::InsufficientProgress => {
            return Err(SolverFailure::InsufficientProgress.into());
        }
        SolverStatus::CallbackTerminated => return Err(SolverFailure::CallbackTerminated.into()),
        SolverStatus::Unsolved => return Err(SolverFailure::Unsolved.into()),
    })
}

/// Solver settings.
#[derive(Debug, Clone)]
pub struct Settings {
    /// Print solver output.
    pub verbose: bool,
    /// Maximum iterations.
    pub max_iter: u32,
    /// Nonnegative time limit in seconds, or positive infinity for no limit.
    pub time_limit: f64,
    /// Finite nonnegative absolute gap tolerance.
    pub tol_gap_abs: f64,
    /// Finite nonnegative relative gap tolerance.
    pub tol_gap_rel: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            verbose: false,
            max_iter: 100,
            time_limit: f64::INFINITY,
            tol_gap_abs: 1e-8,
            tol_gap_rel: 1e-8,
        }
    }
}

impl Settings {
    fn validate(&self) -> Result<()> {
        if self.time_limit.is_nan() || self.time_limit < 0.0 {
            return Err(CvxError::SolverError(
                "time_limit must be nonnegative".into(),
            ));
        }
        for (name, value) in [
            ("tol_gap_abs", self.tol_gap_abs),
            ("tol_gap_rel", self.tol_gap_rel),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(CvxError::SolverError(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        Ok(())
    }
}

/// Solve the canonical minimization problem.
pub(crate) fn solve(problem: &StuffedProblem, settings: &Settings) -> Result<Solution> {
    settings.validate()?;
    // Convert to Clarabel format
    let p = to_clarabel_csc(&problem.p);
    let a = to_clarabel_csc(&problem.a);
    let cones = to_clarabel_cones(&problem.cones);

    // Build Clarabel settings
    let clarabel_settings = DefaultSettingsBuilder::default()
        .verbose(settings.verbose)
        .max_iter(settings.max_iter)
        .time_limit(settings.time_limit)
        .tol_gap_abs(settings.tol_gap_abs)
        .tol_gap_rel(settings.tol_gap_rel)
        .build()
        .map_err(|error| CvxError::SolverError(error.to_string()))?;

    // Create and run solver
    let mut solver = DefaultSolver::new(&p, &problem.q, &a, &problem.b, &cones, clarabel_settings)
        .map_err(|error| CvxError::SolverError(error.to_string()))?;
    solver.solve();

    extract_solution(problem, &solver.solution)
}

/// Recover values only when the backend result represents a primal/dual iterate.
fn extract_solution(problem: &StuffedProblem, result: &DefaultSolution<f64>) -> Result<Solution> {
    let status = solve_status(result.status)?;
    let (value, primal, raw_dual) = match status {
        SolveStatus::Optimal
        | SolveStatus::OptimalInaccurate
        | SolveStatus::MaxIterations
        | SolveStatus::MaxTime => (
            Some(compute_objective(&result.x, &problem.p, &problem.q) + problem.objective_offset),
            Some(unpack_primal(&result.x, &problem.var_map)),
            Some(result.z.clone()),
        ),
        SolveStatus::Infeasible | SolveStatus::InfeasibleInaccurate => {
            (Some(f64::INFINITY), None, None)
        }
        SolveStatus::Unbounded | SolveStatus::UnboundedInaccurate => {
            (Some(f64::NEG_INFINITY), None, None)
        }
    };

    Ok(Solution {
        status,
        value,
        primal,
        raw_dual,
        dual: HashMap::new(),
        compilation: None,
        solve_time: result.solve_time,
        iterations: result.iterations,
    })
}

/// Convert nalgebra CSC to Clarabel CSC.
fn to_clarabel_csc(m: &nalgebra_sparse::CscMatrix<f64>) -> ClarabelCsc<f64> {
    ClarabelCsc::new(
        m.nrows(),
        m.ncols(),
        m.col_offsets().to_vec(),
        m.row_indices().to_vec(),
        m.values().to_vec(),
    )
}

/// Translate the cone blocks without changing their order.
fn to_clarabel_cones(cones: &[Cone]) -> Vec<SupportedConeT<f64>> {
    cones
        .iter()
        .map(|&cone| match cone {
            Cone::Zero(n) => SupportedConeT::ZeroConeT(n),
            Cone::Nonnegative(n) => SupportedConeT::NonnegativeConeT(n),
            Cone::SecondOrder(n) => SupportedConeT::SecondOrderConeT(n),
            Cone::Exponential => SupportedConeT::ExponentialConeT(),
            Cone::Power(alpha) => SupportedConeT::PowerConeT(alpha),
        })
        .collect()
}

/// Unpack primal solution into variable values.
fn unpack_primal(x: &[f64], var_map: &VariableMap) -> HashMap<ExprId, Array> {
    var_map
        .positions
        .iter()
        .map(|(&id, &(start, ref shape))| {
            (id, unpack_array(&x[start..start + shape.size()], shape))
        })
        .collect()
}

/// Compute objective value: `(1/2) x^T P x + q^T x`.
fn compute_objective(x: &[f64], p: &nalgebra_sparse::CscMatrix<f64>, q: &[f64]) -> f64 {
    // q^T x
    let linear: f64 = q.iter().zip(x.iter()).map(|(qi, xi)| qi * xi).sum();

    // (1/2) x^T P x
    let mut quadratic = 0.0;
    for (row, col, val) in p.triplet_iter() {
        if row == col {
            quadratic += 0.5 * *val * x[row] * x[col];
        } else {
            // Off-diagonal (stored as upper triangle, so count once)
            quadratic += *val * x[row] * x[col];
        }
    }

    linear + quadratic
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Shape;
    use crate::sparse::csc_from_triplets;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_solver_status_conversion() {
        for (backend, expected) in [
            (SolverStatus::Solved, SolveStatus::Optimal),
            (SolverStatus::AlmostSolved, SolveStatus::OptimalInaccurate),
            (SolverStatus::PrimalInfeasible, SolveStatus::Infeasible),
            (
                SolverStatus::AlmostPrimalInfeasible,
                SolveStatus::InfeasibleInaccurate,
            ),
            (SolverStatus::DualInfeasible, SolveStatus::Unbounded),
            (
                SolverStatus::AlmostDualInfeasible,
                SolveStatus::UnboundedInaccurate,
            ),
            (SolverStatus::MaxIterations, SolveStatus::MaxIterations),
            (SolverStatus::MaxTime, SolveStatus::MaxTime),
        ] {
            assert_eq!(solve_status(backend).unwrap(), expected, "{backend:?}");
        }
    }

    #[test]
    fn test_extract_solution_reports_solver_failure_reasons() {
        let (problem, mut result, _, _) = extraction_fixture();
        for (status, expected) in [
            (SolverStatus::NumericalError, SolverFailure::NumericalError),
            (
                SolverStatus::InsufficientProgress,
                SolverFailure::InsufficientProgress,
            ),
            (
                SolverStatus::CallbackTerminated,
                SolverFailure::CallbackTerminated,
            ),
            (SolverStatus::Unsolved, SolverFailure::Unsolved),
        ] {
            result.status = status;
            let error = extract_solution(&problem, &result).unwrap_err();
            assert!(matches!(error, CvxError::SolverTerminated(failure) if failure == expected));
            assert!(error.to_string().contains(&format!("{expected:?}")));
        }
        let unknown = CvxError::from(SolverFailure::Unknown);
        assert!(matches!(
            unknown,
            CvxError::SolverTerminated(SolverFailure::Unknown)
        ));
        assert!(unknown.to_string().contains("Unknown"));
    }

    fn extraction_fixture() -> (StuffedProblem, DefaultSolution<f64>, ExprId, ExprId) {
        let scalar = ExprId::new();
        let matrix = ExprId::new();
        let problem = StuffedProblem {
            // Objective: `x_0^2 + x_0 x_1 + x_1^2 + 3 x_0 - x_4 + 7`.
            p: csc_from_triplets(5, 5, vec![0, 0, 1], vec![0, 1, 1], vec![2.0, 1.0, 2.0]),
            q: vec![3.0, 0.0, 0.0, 0.0, -1.0],
            a: nalgebra_sparse::CscMatrix::zeros(2, 5),
            b: vec![0.0; 2],
            cones: vec![Cone::Nonnegative(2)],
            constraint_rows: vec![0..1, 1..2],
            var_map: VariableMap::from_vars(&[
                (scalar, Shape::scalar()),
                (matrix, Shape::matrix(2, 2)),
            ]),
            objective_offset: 7.0,
        };
        let mut result = DefaultSolution::new(5, 2);
        result.x = vec![2.0, 1.0, 3.0, 2.0, 4.0];
        result.z = vec![0.5, 1.5];
        result.solve_time = 0.25;
        result.iterations = 7;
        (problem, result, scalar, matrix)
    }

    #[test]
    fn test_extract_solution_retains_iterates_and_objective() {
        let (problem, mut result, scalar, matrix) = extraction_fixture();
        for status in [
            SolverStatus::Solved,
            SolverStatus::AlmostSolved,
            SolverStatus::MaxIterations,
            SolverStatus::MaxTime,
        ] {
            result.status = status;
            let solution = extract_solution(&problem, &result).unwrap();
            assert_eq!(solution.status, solve_status(status).unwrap());
            assert_abs_diff_eq!(solution.value.unwrap(), 16.0, epsilon = 1e-12);
            assert_abs_diff_eq!(
                solution.primal(scalar).unwrap().as_scalar().unwrap(),
                2.0,
                epsilon = 1e-12
            );
            let Array::Dense(values) = solution.primal(matrix).unwrap() else {
                panic!("matrix variable should retain its shape");
            };
            assert_eq!(values.shape(), (2, 2));
            for (index, expected) in [((0, 0), 1.0), ((0, 1), 2.0), ((1, 0), 3.0), ((1, 1), 4.0)] {
                assert_abs_diff_eq!(values[index], expected, epsilon = 1e-12);
            }
            assert!(solution.compilation.is_none());
            assert!(solution.dual.is_empty());
            let raw_duals = solution.raw_dual.unwrap();
            assert_eq!(raw_duals.len(), 2);
            assert_abs_diff_eq!(raw_duals[0], 0.5, epsilon = 1e-12);
            assert_abs_diff_eq!(raw_duals[1], 1.5, epsilon = 1e-12);
            assert_eq!(solution.iterations, 7);
            assert_abs_diff_eq!(solution.solve_time, 0.25, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_extract_solution_omits_certificates() {
        let (problem, mut result, scalar, _) = extraction_fixture();
        for (status, expected_value) in [
            (SolverStatus::PrimalInfeasible, Some(f64::INFINITY)),
            (SolverStatus::AlmostPrimalInfeasible, Some(f64::INFINITY)),
            (SolverStatus::DualInfeasible, Some(f64::NEG_INFINITY)),
            (SolverStatus::AlmostDualInfeasible, Some(f64::NEG_INFINITY)),
        ] {
            result.status = status;
            let solution = extract_solution(&problem, &result).unwrap();
            assert_eq!(solution.status, solve_status(status).unwrap());
            assert_eq!(solution.value, expected_value, "{status:?}");
            assert!(solution.primal.is_none());
            assert!(solution.primal(scalar).is_none());
            assert!(solution.dual.is_empty());
            assert!(solution.raw_dual.is_none());
            assert!(solution.compilation.is_none());
            assert_eq!(solution.iterations, 7);
            assert_abs_diff_eq!(solution.solve_time, 0.25, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_low_level_solve_preserves_raw_dual_indices() {
        use crate::canon::{ConeConstraint, LinExpr, QuadExpr};
        use crate::expr::Shape;
        use crate::solver::stuff_problem;

        let id = ExprId::new();
        let x = LinExpr::variable(id, Shape::scalar());
        let constraints = [
            ConeConstraint::Nonnegative { a: x.clone() },
            ConeConstraint::Nonnegative {
                a: x.add(&LinExpr::scalar(-1.0)),
            },
        ];
        let stuffed = stuff_problem(
            &QuadExpr::from_linear(x),
            &constraints,
            &[(id, Shape::scalar())],
        );
        let solution = solve(&stuffed, &Settings::default()).unwrap();

        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(solution.compilation.is_none());
        let raw_duals = solution.raw_dual.unwrap();
        assert!(raw_duals[0].abs() < 1e-6);
        assert!((raw_duals[1] - 1.0).abs() < 1e-6);
        assert_eq!(raw_duals.len(), 2);
    }

    #[test]
    fn test_default_settings() {
        let settings = Settings::default();
        assert!(!settings.verbose);
        assert_eq!(settings.max_iter, 100);
    }

    #[test]
    fn test_to_clarabel_cones() {
        let cones = to_clarabel_cones(&[
            Cone::Zero(2),
            Cone::Nonnegative(3),
            Cone::SecondOrder(4),
            Cone::Exponential,
            Cone::Power(0.5),
        ]);
        assert!(matches!(
            cones.as_slice(),
            [
                SupportedConeT::ZeroConeT(2),
                SupportedConeT::NonnegativeConeT(3),
                SupportedConeT::SecondOrderConeT(4),
                SupportedConeT::ExponentialConeT(),
                SupportedConeT::PowerConeT(0.5),
            ]
        ));
    }

    #[test]
    fn test_invalid_settings_report_a_solver_setup_error() {
        let (problem, _, _, _) = extraction_fixture();
        let check_invalid = |settings| {
            assert!(matches!(
                solve(&problem, &settings),
                Err(CvxError::SolverError(_))
            ));
        };
        for invalid in [f64::NAN, f64::NEG_INFINITY, -1.0, f64::INFINITY] {
            if invalid != f64::INFINITY {
                check_invalid(Settings {
                    time_limit: invalid,
                    ..Settings::default()
                });
            }
            check_invalid(Settings {
                tol_gap_abs: invalid,
                ..Settings::default()
            });
            check_invalid(Settings {
                tol_gap_rel: invalid,
                ..Settings::default()
            });
        }
    }
}
