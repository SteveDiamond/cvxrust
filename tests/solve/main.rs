/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Solve integration tests, grouped by behavior.

use cvxrust::{Problem, Solution, SolveStatus};

mod atoms;
mod broadcasting;
mod constant_products;
mod constants;
mod division;
mod domains;
mod matrix;
mod objectives;
mod power;
mod statuses;
mod stress;
mod weighted;

/// Tolerance for comparing floating point results.
const TOL: f64 = 1e-4;

fn solve_without_iterates(problem: &Problem) -> Solution {
    let compiled = problem.compile().unwrap();
    let solution = compiled.solve().expect("expected a solver outcome");
    assert!(compiled.raw_duals(&solution).is_err());
    for id in problem.variables() {
        assert!(solution.primal(id).is_none());
    }
    for constraint in problem.constraints() {
        assert!(solution.dual(constraint.id()).is_none());
        assert!(constraint.dual_value(&solution).is_err());
    }
    solution
}

fn assert_infeasible(problem: Problem) {
    assert!(problem.is_dcp());
    let solution = solve_without_iterates(&problem);
    assert_eq!(solution.status, SolveStatus::Infeasible);
    let expected = if problem.objective().is_minimize() {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    assert_eq!(solution.value, Some(expected));
}
