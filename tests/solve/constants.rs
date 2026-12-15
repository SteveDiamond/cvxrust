/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_abs_diff_eq;
use cvxrust::atoms::slice;
use cvxrust::prelude::*;

fn assert_constant_solution(problem: &Problem, expected: f64) -> Solution {
    assert!(problem.variables().is_empty());
    let solution = problem.solve().expect("constant problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
    assert_abs_diff_eq!(
        problem
            .objective
            .expr()
            .value(&solution)
            .unwrap()
            .as_scalar()
            .unwrap(),
        expected,
        epsilon = 1e-7
    );
    assert!(solution.primal.as_ref().unwrap().is_empty());
    solution
}

#[test]
fn long_constant_bound_folds_before_solving() -> Result<()> {
    let x = variable(());
    let bound = (0..810).fold(constant(0.0), |total, _| total + constant(1.0));
    let solution = Problem::minimize(x.clone())
        .constraint(x.ge(bound))
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 810.0, epsilon = 1e-5);
    Ok(())
}

#[test]
fn constant_objectives_preserve_offsets_and_sense() {
    let scalar = constant(2.0);
    let vector = constant_vec(vec![1.0, -2.0]);
    let p = constant_matrix(vec![2.0, 1.0, 1.0, 2.0], 2, 2);
    let negative_p = constant_matrix(vec![-2.0, -1.0, -1.0, -2.0], 2, 2);
    for (problem, expected) in [
        (Problem::minimize(constant(7.0)).build(), 7.0),
        (Problem::maximize(constant(-3.0)).build(), -3.0),
        (
            Problem::minimize(quad_form(&scalar, &constant(1.0)) + constant(1.0)).build(),
            5.0,
        ),
        (
            Problem::minimize(quad_form(&scalar, &constant(3.0))).build(),
            12.0,
        ),
        (
            Problem::minimize(quad_form(&vector, &p) + constant(4.0)).build(),
            10.0,
        ),
        (
            Problem::maximize(quad_form(&vector, &negative_p) + constant(4.0)).build(),
            -2.0,
        ),
        (
            Problem::minimize(sum_squares(&scalar) + constant(1.0)).build(),
            5.0,
        ),
        (
            Problem::maximize(-sum_squares(&scalar) + constant(1.0)).build(),
            -3.0,
        ),
        (
            Problem::minimize(quad_form(&scalar, &constant(0.0))).build(),
            0.0,
        ),
    ] {
        let solution = assert_constant_solution(&problem, expected);
        assert!(solution.constraint_dual(0).is_none());
    }
}

#[test]
fn exact_vector_norms_preserve_the_square_root_domain() {
    let k = 12_345.0;
    let m = 15_000_001.0;
    for (entries, norm) in [
        (vec![20.0, 99.0], 101.0),
        // Each small square loses one unit when added to the first square.
        (vec![k * k - 1.0, k, k, k, k], k * k + 1.0),
        // Each (7m)^2 rounds down, but the total (10m)^2 is exact.
        (vec![7.0 * m, 7.0 * m, m, m], 10.0 * m),
    ] {
        let x = constant_vec(entries);
        let squared = constant(norm * norm);
        // Rounding a residual below zero makes the square root infeasible.
        for residual in [
            norm2(&x) - constant(norm),
            sum_squares(&x) - &squared,
            quad_over_lin(&x, &squared) - constant(1.0),
        ] {
            let problem = Problem::maximize(power(&residual, 0.5)).build();
            assert_constant_solution(&problem, 0.0);
        }
    }
}

#[test]
fn identical_observations_have_zero_standard_deviation() {
    // The means are exact, but (1.2 / 0.8)^2 is just above a rounding midpoint.
    for (value, n) in [(0.79, 3), (1.2 / 0.8, 8), (1.2 / 0.8, 11)] {
        let x = constant_vec(vec![value; n]);
        let mean = sum(&x) / n as f64;
        let variance = quad_over_lin(&x, &constant(n as f64)) - power(&mean, 2.0);
        let problem = Problem::maximize(sqrt(&variance)).build();
        assert_constant_solution(&problem, 0.0);
    }
}

#[test]
fn quadratic_ratios_with_a_unit_numerator_stay_finite() -> Result<()> {
    let denominator = f64::MIN_POSITIVE;
    for (count, entry) in [(1, 1.0), (4, 0.5), (16, 0.25), (64, 0.125)] {
        let x = constant_vec(vec![entry; count]);
        let quotient = quad_over_lin(&x, &constant(denominator));
        let problem = Problem::minimize(denominator * &quotient).build();
        let solution = assert_constant_solution(&problem, 1.0);
        approx::assert_relative_eq!(
            quotient.value(&solution)?.as_scalar()?,
            denominator.recip(),
            max_relative = 1e-14
        );
    }
    Ok(())
}

#[test]
fn squared_norms_preserve_finite_objectives_at_extreme_scales() -> Result<()> {
    let a = (f64::MAX / 2.0).sqrt();
    let x = constant_vec(vec![a, a]);
    for input in [&x, &constant(f64::MAX.sqrt())] {
        let squared = Problem::minimize(sum_squares(input)).solve()?;
        assert_eq!(squared.status, SolveStatus::Optimal);
        approx::assert_relative_eq!(squared.value.unwrap(), f64::MAX, max_relative = 1e-14);
    }

    for (numerator, denominator, expected) in [
        (x, f64::MAX, 1.0),
        (constant(-f64::MAX), f64::MAX, f64::MAX),
        (constant(0.5), f64::MAX, 0.25 / f64::MAX),
        (
            constant_vec(vec![0.75; 4]),
            f64::MIN_POSITIVE,
            2.25 / f64::MIN_POSITIVE,
        ),
        (constant_vec(vec![1e-200; 2]), 1e-200, 2e-200),
        (constant_vec(vec![1e200; 2]), 1e200, 2e200),
    ] {
        let quotient = quad_over_lin(&numerator, &constant(denominator));
        let solution = Problem::minimize(quotient.clone()).solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        for value in [
            solution.value.unwrap(),
            quotient.value(&solution)?.as_scalar()?,
        ] {
            approx::assert_relative_eq!(value, expected, epsilon = 0.0, max_relative = 1e-14);
        }
    }
    Ok(())
}

#[test]
fn singleton_slice_norm_objectives_preserve_extreme_magnitudes() {
    for magnitude in [1e-200, 1e200] {
        let x = reshape(&constant_vec(vec![-magnitude, 0.0]), 2);
        let objective = (1.0 / magnitude) * norm2(&slice(&x, 0, 1));
        for problem in [
            Problem::minimize(objective.clone()).build(),
            Problem::maximize(objective).build(),
        ] {
            assert_constant_solution(&problem, 1.0);
        }
    }
}

#[test]
fn feasible_constant_constraints_preserve_explicit_dual_mapping() {
    let problem = Problem::minimize(constant(4.0))
        .subject_to([
            constant_vec(vec![1.0, 2.0]).ge(0.0),
            constant(2.0).eq(2.0),
            Constraint::soc(constant(5.0), constant_vec(vec![3.0, 4.0])),
        ])
        .build();
    let solution = assert_constant_solution(&problem, 4.0);
    let rows = solution.constraint_rows.as_ref().unwrap();
    assert_eq!(rows.len(), problem.constraints.len());
    for (index, size) in [2, 1, 3].into_iter().enumerate() {
        assert_eq!(rows[index].len(), size);
        assert!(solution.constraint_dual(index).unwrap().is_finite());
    }
    assert!(solution.constraint_dual(3).is_none());
}

#[test]
fn infeasible_constant_constraints_return_outcomes() {
    for constraint in [
        constant(1.0).eq(2.0),
        constant_vec(vec![1.0, -1.0]).ge(0.0),
        Constraint::soc(constant(4.0), constant_vec(vec![3.0, 4.0])),
    ] {
        let problem = Problem::minimize(constant(7.0))
            .constraint(constraint)
            .build();
        assert!(problem.is_dcp());
        let solution = problem.solve().expect("infeasibility is a solver outcome");
        assert_eq!(solution.status, SolveStatus::Infeasible);
        assert_eq!(solution.value, Some(f64::INFINITY));
        assert!(solution.primal.is_none());
        assert!(solution.dual.is_none());
    }
}
