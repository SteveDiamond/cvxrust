/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Variable sign domains and explicit constraint duals.

use super::{TOL, assert_infeasible};
use cvxrust::prelude::*;
use nalgebra::DMatrix;

fn solve_sign_attribute(problem: &Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem
        .solve()
        .expect("sign-constrained problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    let reported = solution.value.unwrap();
    let evaluated = problem
        .objective()
        .expr()
        .value(&solution)
        .unwrap()
        .as_scalar()
        .unwrap();
    assert!(
        (reported - expected).abs() < TOL,
        "{reported} != {expected}"
    );
    assert!((reported - evaluated).abs() < TOL);
    solution
}

#[test]
fn sign_attribute_scalar_objectives() -> Result<()> {
    for (x, target) in [
        (VariableBuilder::new(()).nonneg().build(), -1.0),
        (VariableBuilder::new(()).nonpos().build(), 1.0),
    ] {
        let problem = Problem::minimize(sum_squares(&(&x - constant(target))));
        let solution = solve_sign_attribute(&problem, 1.0);
        assert!(x.value(&solution)?.as_scalar()?.abs() < TOL);
    }

    let x = VariableBuilder::new(()).nonneg().build();
    let y = VariableBuilder::new(()).nonpos().build();
    for (variable, problem) in [
        (x.clone(), Problem::minimize(x)),
        (y.clone(), Problem::maximize(y)),
    ] {
        let solution = solve_sign_attribute(&problem, 0.0);
        assert!(variable.value(&solution)?.as_scalar()?.abs() < TOL);
    }
    Ok(())
}

#[test]
fn sign_attribute_vector_and_matrix_projection() {
    // Matrix data are column-major: rows [1, -2, 3] and [-4, 5, -6].
    for (shape, data) in [
        (Shape::vector(3), vec![-2.0_f64, 1.0, -3.0]),
        (Shape::matrix(2, 3), vec![1.0, -4.0, -2.0, 5.0, 3.0, -6.0]),
    ] {
        for nonnegative in [true, false] {
            let x = VariableBuilder::new(shape.clone());
            let x = if nonnegative { x.nonneg() } else { x.nonpos() }.build();
            let target = constant(DMatrix::from_vec(shape.rows(), shape.cols(), data.clone()));
            let expected: Vec<_> = data
                .iter()
                .map(|&value| {
                    if nonnegative {
                        value.max(0.0)
                    } else {
                        value.min(0.0)
                    }
                })
                .collect();
            let objective_value = data
                .iter()
                .zip(&expected)
                .map(|(target, projected)| (target - projected).powi(2))
                .sum();
            let problem = Problem::minimize(sum_squares(&(&x - target)));
            let solution = solve_sign_attribute(&problem, objective_value);
            let values = x.value(&solution).unwrap();
            for (i, expected) in expected.iter().enumerate() {
                assert!((values[(i % shape.rows(), i / shape.rows())] - expected).abs() < TOL);
            }
        }
    }
}

#[test]
fn sign_attribute_constraint_only_conflicts() {
    for (x, forbidden) in [
        (VariableBuilder::new(()).nonneg().build(), -1.0),
        (VariableBuilder::new(()).nonpos().build(), 1.0),
    ] {
        let inequality = if forbidden < 0.0 {
            x.le(forbidden)
        } else {
            x.ge(forbidden)
        };
        for constraint in [x.eq(forbidden), inequality] {
            assert_infeasible(Problem::minimize(constant(0.0)).subject_to([constraint]));
        }
    }
}

#[test]
fn sign_attribute_soc_arguments() {
    let t = VariableBuilder::new(()).nonpos().build();
    let x = VariableBuilder::new(2).nonneg().build();
    for constraint in [
        Constraint::soc(t, constant(vec![1.0, 0.0])),
        Constraint::soc(constant(1.0), x + constant(vec![2.0, 0.0])),
    ] {
        assert_infeasible(Problem::minimize(constant(0.0)).subject_to([constraint]));
    }
}

#[test]
fn sign_attribute_setters_replace_previous_attribute() -> Result<()> {
    for (x, target) in [
        (VariableBuilder::new(()).nonneg().nonpos().build(), -1.0),
        (VariableBuilder::new(()).nonpos().nonneg().build(), 1.0),
    ] {
        let problem = Problem::minimize(sum_squares(&(&x - constant(target))));
        let solution = solve_sign_attribute(&problem, 0.0);
        assert!((x.value(&solution)?.as_scalar()? - target).abs() < TOL);
    }
    Ok(())
}

#[test]
fn sign_attribute_dual_ignores_implicit_scalar_bound() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(x.clone()).subject_to([x.ge(1.0)]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // The explicit x >= 1 bound is active; the implicit x >= 0 bound is slack.
    assert!((constraints[0].dual_value(&solution)?.as_scalar()? - 1.0).abs() < TOL);
    assert!(compiled.constraint_rows(1).is_none());
    let raw_duals = compiled.raw_duals(&solution)?;
    assert_eq!(raw_duals.len(), 2);
    assert!(raw_duals[0].abs() < TOL);
    assert!((raw_duals[1] - 1.0).abs() < TOL);
    Ok(())
}

#[test]
fn sign_attribute_duals_follow_mixed_constraint_order() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let y = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(constant(2.0) * &x + constant(3.0) * &y)
        .subject_to([x.ge(1.0), y.eq(2.0)]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // Stationarity gives multipliers 2 for x >= 1 and -3 for y - 2 == 0.
    assert!((constraints[0].dual_value(&solution)?.as_scalar()? - 2.0).abs() < TOL);
    assert!((constraints[1].dual_value(&solution)?.as_scalar()? + 3.0).abs() < TOL);
    assert!(compiled.constraint_rows(2).is_none());
    // Raw solver rows still place equalities before inequalities.
    assert!((compiled.raw_duals(&solution)?[0] + 3.0).abs() < TOL);
    Ok(())
}

#[test]
fn sign_attribute_duals_preserve_all_vector_components() -> Result<()> {
    let x = VariableBuilder::new(2).nonneg().build();
    let y = VariableBuilder::new(()).nonpos().build();
    let objective = sum(&(constant(vec![1.0, 2.0]) * &x)) + constant(3.0) * &y;
    let problem =
        Problem::minimize(objective).subject_to([x.ge(constant(vec![1.0, 2.0])), y.ge(-1.0)]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // The vector constraint has dual [1, 2], and the scalar constraint has dual 3.
    let dual = constraints[0].dual_value(&solution)?;
    assert_eq!(dual.size(), 2);
    assert!((dual[(0, 0)] - 1.0).abs() < TOL);
    assert!((dual[(1, 0)] - 2.0).abs() < TOL);
    assert!((constraints[1].dual_value(&solution)?.as_scalar()? - 3.0).abs() < TOL);
    assert!(compiled.constraint_rows(2).is_none());
    Ok(())
}

#[test]
fn sign_attribute_duals_map_soc_and_constraint_only_domains() -> Result<()> {
    let t = VariableBuilder::new(()).nonneg().build();
    let x = VariableBuilder::new(2).nonneg().build();
    let y = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(constant(2.0) * &t + constant(3.0) * &y).subject_to([
        Constraint::soc(t.clone(), x.clone()),
        x.eq(constant(vec![3.0, 4.0])),
        y.ge(1.0),
    ]);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let constraints = problem.constraints();

    // At t = ||[3, 4]|| = 5, the SOC dual is [2, -1.2, -1.6].
    // The equality dual is [-1.2, -1.6], and y >= 1 has multiplier 3.
    let soc = constraints[0].dual_value(&solution)?;
    let equality = constraints[1].dual_value(&solution)?;
    assert_eq!(soc.size(), 3);
    assert!((soc[(0, 0)] - 2.0).abs() < TOL);
    assert!((soc[(1, 0)] + 1.2).abs() < TOL);
    assert!((soc[(2, 0)] + 1.6).abs() < TOL);
    assert_eq!(equality.size(), 2);
    assert!((equality[(0, 0)] + 1.2).abs() < TOL);
    assert!((equality[(1, 0)] + 1.6).abs() < TOL);
    assert!((constraints[2].dual_value(&solution)?.as_scalar()? - 3.0).abs() < TOL);
    assert!(compiled.constraint_rows(3).is_none());
    Ok(())
}

#[test]
fn sign_attribute_dual_absent_without_explicit_constraints() -> Result<()> {
    let x = VariableBuilder::new(()).nonneg().build();
    let problem = Problem::minimize(x);
    let compiled = problem.compile()?;
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);

    assert!(compiled.constraint_rows(0).is_none());
    assert!((compiled.raw_duals(&solution)?[0] - 1.0).abs() < TOL);
    Ok(())
}
