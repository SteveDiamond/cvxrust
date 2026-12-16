/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::assert_infeasible;
use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

fn assert_constant_solution(problem: &Problem, expected: f64) -> Solution {
    assert!(problem.variables().is_empty());
    let solution = problem.solve().expect("constant problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
    assert_abs_diff_eq!(
        problem
            .objective()
            .expr()
            .value(&solution)
            .unwrap()
            .as_scalar()
            .unwrap(),
        expected,
        epsilon = 1e-7
    );
    assert!(solution.primal(problem.objective().expr().id()).is_none());
    solution
}

#[test]
fn long_constant_bound_folds_before_solving() -> Result<()> {
    let x = variable(());
    let bound = (0..2300).fold(constant(0.0), |total, _| total + constant(1.0));
    let solution = Problem::minimize(x.clone())
        .subject_to([x.ge(bound)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 2300.0, epsilon = 1e-5);
    Ok(())
}

#[test]
fn folded_constraint_checks_deep_denominators_without_recursion() -> Result<()> {
    let x = variable(());
    let y = (0..1000).fold(constant(-2.0), |value, _| sum(&abs(&value)));
    let ratio = quad_over_lin(&constant(2.0), &y);
    let solution = Problem::minimize(x.clone())
        .subject_to([x.ge(ratio)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 2.0, epsilon = 1e-7);
    assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-12);
    Ok(())
}

#[test]
fn nested_sparse_ratios_validate_without_recursion() -> Result<()> {
    let rows = isize::MAX as usize / size_of::<f64>();
    let oversized =
        CscMatrix::try_from_csc_data(rows, 2, vec![0, 1, 1], vec![0], vec![1.0]).unwrap();
    for matrix in [CscMatrix::identity(1), oversized] {
        let one = constant(matrix);
        let bound = (0..2000).fold(constant(1.0), |y, _| quad_over_lin(&one, &y));
        let x = variable(());
        let compiled = Problem::minimize(x.clone())
            .subject_to([x.ge(bound)])
            .compile()?;
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-7);
    }
    Ok(())
}

#[test]
fn constant_objectives_preserve_offsets_and_sense() {
    let scalar = constant(2.0);
    let vector = constant(vec![1.0, -2.0]);
    let p = constant(DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 2.0]));
    let negative_p = constant(DMatrix::from_vec(2, 2, vec![-2.0, -1.0, -1.0, -2.0]));
    for (problem, expected) in [
        (Problem::minimize(constant(7.0)), 7.0),
        (Problem::maximize(constant(-3.0)), -3.0),
        (
            Problem::minimize(quad_form(&scalar, &constant(1.0)) + constant(1.0)),
            5.0,
        ),
        (Problem::minimize(quad_form(&scalar, &constant(3.0))), 12.0),
        (
            Problem::minimize(quad_form(&vector, &p) + constant(4.0)),
            10.0,
        ),
        (
            Problem::maximize(quad_form(&vector, &negative_p) + constant(4.0)),
            -2.0,
        ),
        (Problem::minimize(sum_squares(&scalar) + constant(1.0)), 5.0),
        (
            Problem::maximize(-sum_squares(&scalar) + constant(1.0)),
            -3.0,
        ),
        (Problem::minimize(quad_form(&scalar, &constant(0.0))), 0.0),
    ] {
        assert_constant_solution(&problem, expected);
        assert!(problem.constraints().is_empty());
        assert!(problem.compile().unwrap().constraint_rows(0).is_none());
    }
}

#[test]
fn selected_constants_retain_domain_checks_after_discarding_overflow() {
    let overflow = sum_squares(&constant(f64::MAX));
    let select = |value| index(&vstack(vec![overflow.clone(), constant(value)]), 1);
    let ratio = quad_over_lin(&constant(0.0), &select(0.0));
    assert_infeasible(Problem::minimize(ratio.clone()));
    assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    assert_constant_solution(&Problem::maximize(norm1(&select(2.0))), 2.0);

    // Discarding an entry must still enforce its mathematical domain.
    let invalid = index(&vstack(vec![log(&constant(-1.0)), constant(2.0)]), 1);
    assert_infeasible(Problem::minimize(invalid));
}

#[test]
fn quadratic_ratios_reject_known_nonpositive_denominators() {
    let x = variable(());
    let overflow = sum_squares(&constant(f64::MAX));
    let zero = index(&vstack(vec![-&overflow, constant(0.0)]), 1);
    let selected = index(&vstack(vec![overflow, x.clone(), constant(0.0)]), 2);
    for denominator in [
        zero,
        selected,
        0.0 * norm_inf(&abs(&x)),
        constant(0.0),
        constant(-1.0),
    ] {
        let ratio = quad_over_lin(&x, &denominator);
        assert_infeasible(Problem::minimize(ratio.clone()));
        assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));
    }
}

#[test]
fn quadratic_ratios_respect_the_sign_of_a_variable_denominator() -> Result<()> {
    let x = variable(());
    let nonpositive = -norm_inf(&abs(&x));
    let ratio = quad_over_lin(&x, &nonpositive);
    assert_infeasible(Problem::minimize(ratio.clone()));
    assert_infeasible(Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]));

    let shifted = nonpositive + constant(1.0);
    let solution = Problem::minimize(quad_over_lin(&x, &shifted)).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
    Ok(())
}

#[test]
fn quadratic_ratios_check_optimal_points_against_the_original_domain() -> Result<()> {
    let x = variable(());
    // The sign rules cannot prove x - |x| <= 0. The closed cone admits x = 0.
    let denominator = &x - norm_inf(&abs(&x));
    let ratio = quad_over_lin(&x, &denominator);
    // The conic coefficients cancel, but the offset is lost when evaluating at x = 1.
    let rounded = &x + constant(1e-20) - &x;
    for problem in [
        Problem::minimize(ratio.clone()),
        Problem::minimize(constant(1.0)).subject_to([ratio.le(1.0)]),
        Problem::minimize(quad_over_lin(&constant(0.0), &rounded)).subject_to([x.eq(1.0)]),
    ] {
        let compiled = problem.compile()?;
        assert!(matches!(compiled.solve(), Err(CvxError::SolverError(_))));
        let limited = compiled.solve_with(Settings {
            max_iter: 0,
            ..Settings::default()
        })?;
        assert_eq!(limited.status, SolveStatus::MaxIterations);
    }

    // No fixed lower bound on positive denominators.
    let shifted = denominator + constant(1e-8);
    let solution = Problem::minimize(quad_over_lin(&x, &shifted)).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert!(shifted.value(&solution)?.as_scalar()? > 0.0);
    assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
    Ok(())
}

#[test]
fn quadratic_ratios_check_denominators_before_semidefinite_correction() -> Result<()> {
    // The correction drops a tiny negative eigenvalue. The original form still
    // evaluates to -1, so the original denominator is zero.
    let p = constant(DMatrix::from_vec(
        2,
        2,
        vec![1.0, 0.0, 0.0, -2.0_f64.powi(-54)],
    ));
    let y = constant(1.0) + quad_form(&constant(vec![0.0, 2.0_f64.powi(27)]), &p);
    let x = variable(());
    for numerator in [x.clone(), constant(1.0), constant(CscMatrix::identity(2))] {
        let ratio = quad_over_lin(&numerator, &y);
        for problem in [
            Problem::minimize(ratio.clone()).subject_to([x.eq(1.0)]),
            Problem::minimize(constant(1.0)).subject_to([x.eq(1.0), ratio.le(3.0)]),
        ] {
            assert!(matches!(
                problem.compile()?.solve(),
                Err(CvxError::SolverError(_))
            ));
        }
    }
    Ok(())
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
        let x = constant(entries);
        let squared = constant(norm * norm);
        // Rounding a residual below zero makes the square root infeasible.
        for residual in [
            norm2(&x) - constant(norm),
            sum_squares(&x) - &squared,
            quad_over_lin(&x, &squared) - constant(1.0),
        ] {
            let problem = Problem::maximize(power(&residual, 0.5));
            assert_constant_solution(&problem, 0.0);
        }
    }
}

#[test]
fn identical_observations_have_zero_standard_deviation() {
    // The means are exact, but (1.2 / 0.8)^2 is just above a rounding midpoint.
    for (value, n) in [(0.79, 3), (1.2 / 0.8, 8), (1.2 / 0.8, 11)] {
        let x = constant(vec![value; n]);
        let mean = sum(&x) / n as f64;
        let variance = quad_over_lin(&x, &constant(n as f64)) - power(&mean, 2.0);
        let problem = Problem::maximize(sqrt(&variance));
        assert_constant_solution(&problem, 0.0);
    }
}

#[test]
fn quadratic_ratios_with_a_unit_numerator_stay_finite() -> Result<()> {
    let denominator = f64::MIN_POSITIVE;
    for (count, entry) in [(1, 1.0), (4, 0.5), (16, 0.25), (64, 0.125)] {
        let x = constant(vec![entry; count]);
        let quotient = quad_over_lin(&x, &constant(denominator));
        let problem = Problem::minimize(denominator * &quotient);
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
    let x = constant(vec![a, a]);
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
            constant(vec![0.75; 4]),
            f64::MIN_POSITIVE,
            2.25 / f64::MIN_POSITIVE,
        ),
        (constant(vec![1e-200; 2]), 1e-200, 2e-200),
        (constant(vec![1e200; 2]), 1e200, 2e200),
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
        let x = reshape(&constant(vec![-magnitude, 0.0]), 2);
        let objective = (1.0 / magnitude) * norm2(&slice(&x, 0, 1));
        for problem in [
            Problem::minimize(objective.clone()),
            Problem::maximize(objective),
        ] {
            assert_constant_solution(&problem, 1.0);
        }
    }
}

#[test]
fn feasible_constant_constraints_preserve_explicit_dual_mapping() -> Result<()> {
    let problem = Problem::minimize(constant(4.0)).subject_to([
        constant(vec![1.0, 2.0]).ge(0.0),
        constant(2.0).eq(2.0),
        Constraint::soc(constant(5.0), constant(vec![3.0, 4.0])),
    ]);
    let solution = assert_constant_solution(&problem, 4.0);
    let compiled = problem.compile()?;
    assert_eq!(problem.constraints().len(), 3);
    for (index, size) in [2, 1, 3].into_iter().enumerate() {
        assert_eq!(compiled.constraint_rows(index).unwrap().len(), size);
        let dual = problem.constraints()[index].dual_value(&solution)?;
        assert_eq!(dual.size(), size);
        for row in 0..size {
            assert!(dual[(row, 0)].is_finite());
        }
    }
    assert!(compiled.constraint_rows(3).is_none());
    Ok(())
}

#[test]
fn infeasible_constant_constraints_return_outcomes() {
    for constraint in [
        constant(1.0).eq(2.0),
        constant(vec![1.0, -1.0]).ge(0.0),
        Constraint::soc(constant(4.0), constant(vec![3.0, 4.0])),
    ] {
        let problem = Problem::minimize(constant(7.0)).subject_to([constraint]);
        assert_infeasible(problem);
    }
}
