/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Regression tests that construct internal expression nodes or inspect canonical forms.

use crate::prelude::*;
use approx::assert_abs_diff_eq;

mod blocks;
mod domains;
mod matrix;
mod objectives;
mod semidefinite;
mod weighted;

const TOL: f64 = 1e-4;

fn solve(problem: &Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem.solve().unwrap();
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-5);
    assert_abs_diff_eq!(
        problem
            .objective()
            .expr()
            .value(&solution)
            .unwrap()
            .as_scalar()
            .unwrap(),
        expected,
        epsilon = 1e-5
    );
    solution
}

fn assert_infeasible(problem: Problem) {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("infeasibility is a solver outcome");
    assert_eq!(solution.status, SolveStatus::Infeasible);
    assert_eq!(solution.value, Some(f64::INFINITY));
    assert!(solution.primal.is_none());
    assert!(solution.raw_dual.is_none());
    assert!(solution.dual.is_empty());
}
