/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::finish_solution;
use crate::expr::ExprKind;
use crate::prelude::*;
use approx::assert_abs_diff_eq;

pub(crate) const TOL: f64 = 1e-4;

pub(crate) fn solve(problem: &Problem, expected: f64) -> Solution {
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

pub(crate) fn assert_infeasible(problem: Problem) {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("infeasibility is a solver outcome");
    assert_eq!(solution.status, SolveStatus::Infeasible);
    assert_eq!(solution.value, Some(f64::INFINITY));
    assert!(solution.primal.is_none());
    assert!(solution.raw_dual.is_none());
    assert!(solution.dual.is_empty());
}

fn solution_fixture(status: SolveStatus, value: Option<f64>) -> Solution {
    Solution {
        status,
        value,
        primal: None,
        dual: Default::default(),
        raw_dual: None,
        compilation: None,
        solve_time: 0.25,
        iterations: 7,
    }
}

#[test]
fn test_finish_solution_preserves_infinite_outcomes() {
    for (status, value) in [
        (SolveStatus::Infeasible, f64::INFINITY),
        (SolveStatus::InfeasibleInaccurate, f64::INFINITY),
        (SolveStatus::Unbounded, f64::NEG_INFINITY),
        (SolveStatus::UnboundedInaccurate, f64::NEG_INFINITY),
    ] {
        for negate in [false, true] {
            let objective = if negate {
                Objective::Maximize(variable(()))
            } else {
                Objective::Minimize(variable(()))
            };
            let result =
                finish_solution(solution_fixture(status, Some(value)), &objective).unwrap();
            assert_eq!(result.status, status);
            let expected = if negate { -value } else { value };
            assert_eq!(result.value, Some(expected));
            assert!(result.primal.is_none());
            assert!(result.dual.is_empty());
            assert!(result.raw_dual.is_none());
            assert_eq!(result.iterations, 7);
            assert!((result.solve_time - 0.25).abs() < 1e-12);
        }
    }
}

#[test]
fn test_finish_solution_evaluates_original_objective() -> Result<()> {
    let x = variable(());
    let id = x.id();
    for status in [
        SolveStatus::Optimal,
        SolveStatus::OptimalInaccurate,
        SolveStatus::MaxIterations,
        SolveStatus::MaxTime,
    ] {
        for (objective, expected) in [
            (
                Objective::Minimize(norm2(&(&x - constant(4.0))) + constant(7.0)),
                8.0,
            ),
            (
                Objective::Maximize(-norm2(&(&x - constant(4.0))) + constant(7.0)),
                6.0,
            ),
        ] {
            let mut solution = solution_fixture(status, Some(99.0));
            solution.primal = Some([(id, Array::Scalar(3.0))].into());
            let constraints = [x.ge(0.0), x.le(4.0)];
            solution.raw_dual = Some(vec![0.5, 1.5]);
            solution.dual = [
                (constraints[0].id(), Array::Scalar(0.5)),
                (constraints[1].id(), Array::Scalar(1.5)),
            ]
            .into();
            let result = finish_solution(solution, &objective)?;
            assert_eq!(result.status, status);
            assert!((result.value.unwrap() - expected).abs() < 1e-12);
            assert!((x.value(&result)?.as_scalar()? - 3.0).abs() < 1e-12);
            assert!((result.dual(constraints[0].id()).unwrap().as_scalar()? - 0.5).abs() < 1e-12);
            assert!((result.dual(constraints[1].id()).unwrap().as_scalar()? - 1.5).abs() < 1e-12);
            assert_eq!(result.raw_dual, Some(vec![0.5, 1.5]));
            assert_eq!(result.iterations, 7);
            assert!((result.solve_time - 0.25).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn test_finish_solution_preserves_nonfinite_evaluation() -> Result<()> {
    let x = variable(());
    let id = x.id();
    for status in [
        SolveStatus::Optimal,
        SolveStatus::OptimalInaccurate,
        SolveStatus::MaxIterations,
        SolveStatus::MaxTime,
    ] {
        for primal in [0.0, -1.0] {
            for (objective, at_zero) in [
                (Objective::Minimize(-log(&x)), f64::INFINITY),
                (Objective::Maximize(log(&x)), f64::NEG_INFINITY),
            ] {
                let mut solution = solution_fixture(status, Some(99.0));
                solution.primal = Some([(id, Array::Scalar(primal))].into());
                let result = finish_solution(solution, &objective)?;
                assert_eq!(result.status, status);
                assert!((x.value(&result)?.as_scalar()? - primal).abs() < 1e-12);
                if primal == 0.0 {
                    assert_eq!(result.value, Some(at_zero));
                } else {
                    assert!(result.value.unwrap().is_nan());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_finish_solution_propagates_evaluation_errors() {
    let x = variable(());
    let id = x.id();
    let objective = Objective::Minimize(x);
    for status in [
        SolveStatus::Optimal,
        SolveStatus::OptimalInaccurate,
        SolveStatus::MaxIterations,
        SolveStatus::MaxTime,
    ] {
        let solution = solution_fixture(status, Some(99.0));
        let expected = objective.expr().value(&solution).unwrap_err();
        let actual = finish_solution(solution, &objective).unwrap_err();
        match (actual, expected) {
            (CvxError::InvalidProblem(actual), CvxError::InvalidProblem(expected)) => {
                assert_eq!(actual, expected);
            }
            errors => panic!("unexpected evaluation errors: {errors:?}"),
        }

        let mut solution = solution_fixture(status, Some(99.0));
        solution.primal = Some([(id, Array::from(vec![1.0, 2.0]))].into());
        assert!(matches!(
            finish_solution(solution, &objective),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_finish_solution_rejects_non_scalar_objective_value() -> Result<()> {
    let objective = Objective::Minimize(constant(vec![1.0, 2.0]));
    for status in [
        SolveStatus::Optimal,
        SolveStatus::OptimalInaccurate,
        SolveStatus::MaxIterations,
        SolveStatus::MaxTime,
    ] {
        let solution = solution_fixture(status, Some(99.0));
        assert_eq!(objective.expr().value(&solution)?.size(), 2);
        assert!(matches!(
            finish_solution(solution, &objective),
            Err(CvxError::InvalidProblem(_))
        ));
    }
    Ok(())
}

#[test]
fn test_problem_without_constraints() {
    let x = variable(5);
    let problem = Problem::minimize(sum(&x));
    assert!(problem.is_dcp());
    assert!(problem.constraints().is_empty());
}

#[test]
fn test_variable_shapes_retain_last_occurrence_in_problem_order() {
    let x = variable(2);
    let y = variable(3);
    let x_id = x.id();
    let y_id = y.id();
    let with_shape = |shape| x.with_variable_data(|v| v.shape = shape);
    let objective = crate::atoms::vstack(vec![
        y,
        with_shape(Shape::vector(4)),
        with_shape(Shape::vector(5)),
    ]);
    let problem = Problem::minimize(sum(&objective));
    assert_eq!(
        problem.variable_shapes(),
        vec![(x_id, Shape::vector(5)), (y_id, Shape::vector(3))]
    );

    let problem = problem.subject_to([with_shape(Shape::vector(6)).eq(0.0)]);
    assert_eq!(
        problem.variable_shapes(),
        vec![(x_id, Shape::vector(6)), (y_id, Shape::vector(3))]
    );

    let problem = problem.subject_to([Constraint::soc(
        with_shape(Shape::scalar()),
        with_shape(Shape::vector(7)),
    )]);
    assert_eq!(
        problem.variable_shapes(),
        vec![(x_id, Shape::vector(7)), (y_id, Shape::vector(3))]
    );
    assert_eq!(problem.variables(), vec![x_id, y_id]);
    assert!(matches!(
        problem.validate(),
        Err(CvxError::InvalidProblem(_))
    ));
}

#[test]
fn solve_checks_each_variable_occurrence_before_deduplication() {
    let x = variable(());
    let other = x.with_variable_data(|data| data.shape = vec![1, 1, 2].into());

    for problem in [
        Problem::minimize(sum_axis(&other, 2)).subject_to([x.eq(1.0)]),
        Problem::minimize(constant(0.0)).subject_to([sum(&other).eq(1.0), x.eq(1.0)]),
    ] {
        assert_eq!(problem.variable_shapes(), vec![(x.id(), Shape::scalar())]);
        assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn shared_variable_ids_require_matching_storage_dimensions() -> Result<()> {
    let x = variable(2);
    let with_shape = |shape| x.with_variable_data(|data| data.shape = shape);

    for shape in [Shape::scalar(), Shape::vector(0), Shape::matrix(1, 2)] {
        let other = with_shape(shape);
        for problem in [
            Problem::minimize(sum(&x)).subject_to([other.eq(1.0)]),
            Problem::minimize(constant(0.0)).subject_to([sum(&other).eq(2.0), x.eq(1.0)]),
        ] {
            assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
        }
    }

    let column = with_shape(Shape::matrix(2, 1));
    let solution = Problem::minimize(sum(&x))
        .subject_to([column.eq(1.0)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), 2.0, epsilon = 1e-7);
    Ok(())
}

#[test]
fn incompatible_stack_operands_return_errors() -> Result<()> {
    let context = Problem::minimize(constant(0.0)).solve()?;
    assert_eq!(context.status, SolveStatus::Optimal);
    for expr in [
        Expr::new(ExprKind::HStack(vec![ones(2), ones(3)])),
        Expr::new(ExprKind::VStack(vec![ones((1, 2)), ones((1, 3))])),
    ] {
        assert!(matches!(
            expr.value(&context),
            Err(CvxError::InvalidProblem(_))
        ));
        assert!(matches!(
            Problem::minimize(sum(&expr)).solve(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
    Ok(())
}

#[test]
fn test_reductions_reject_unrepresentable_variable_shapes() {
    for x in [
        variable(usize::MAX),
        variable((usize::MAX, 2)),
        crate::sum_axis(&variable((usize::MAX, 0)), 1),
        crate::sum_axis(&variable((0, usize::MAX)), 0),
        crate::diag(&variable(1usize << (usize::BITS / 2))),
    ] {
        let problem = Problem::minimize(sum(&x));
        assert!(matches!(
            problem.validate(),
            Err(CvxError::InvalidProblem(_))
        ));
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_validate_rejects_non_scalar_cone_arguments() {
    let x = variable(3);
    for bound in [variable(0), variable(2), variable((2, 1))] {
        for problem in [
            Problem::minimize(crate::atoms::quad_over_lin(&x, &bound)),
            Problem::minimize(sum(&x)).subject_to([Constraint::soc(bound, x.clone())]),
        ] {
            assert!(matches!(
                problem.validate(),
                Err(CvxError::InvalidProblem(_))
            ));
            assert!(matches!(
                problem.compile(),
                Err(CvxError::InvalidProblem(_))
            ));
            assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn test_minimize_convex_is_dcp() {
    let x = variable(5);
    let problem = Problem::minimize(norm2(&x));
    assert!(problem.is_dcp());
}

#[test]
fn test_maximize_convex_not_dcp() {
    let x = variable(5);
    let problem = Problem::maximize(norm2(&x));
    assert!(!problem.is_dcp());
}

#[test]
fn test_minimize_concave_not_dcp() {
    let x = variable(5);
    let neg_norm = -norm2(&x);
    let problem = Problem::minimize(neg_norm);
    assert!(!problem.is_dcp());
}

#[test]
fn test_maximize_concave_is_dcp() {
    let x = variable(5);
    let neg_norm = -norm2(&x);
    let problem = Problem::maximize(neg_norm);
    assert!(problem.is_dcp());
}

#[test]
fn test_problem_with_constraints() {
    let x = variable(5);
    let c = constant(1.0);
    let problem = Problem::minimize(sum(&x)).subject_to([x.ge(c)]);
    assert!(problem.is_dcp());
}

#[test]
fn test_solve_simple_lp() {
    // Minimize sum(x) subject to x >= 1
    // Optimal: x = [1, 1, 1, 1, 1], value = 5
    let x = variable(5);
    let one = constant(1.0);
    let result = Problem::minimize(sum(&x))
        .subject_to([x.ge(one)])
        .solve()
        .expect("solve failed");

    assert_eq!(result.status, SolveStatus::Optimal);
    let value = result.value.expect("no value");
    assert!((value - 5.0).abs() < 1e-4, "Expected ~5.0, got {}", value);
}

#[test]
fn test_solve_norm2_minimization() {
    // Minimize ||x||_2 subject to sum(x) = 5
    // Optimal: x = [1, 1, 1, 1, 1], ||x||_2 = sqrt(5)
    let x = variable(5);
    let five = constant(5.0);
    let result = Problem::minimize(norm2(&x))
        .subject_to([sum(&x).eq(five)])
        .solve()
        .expect("solve failed");

    assert_eq!(result.status, SolveStatus::Optimal);
    let value = result.value.expect("no value");
    let expected = (5.0_f64).sqrt();
    assert!(
        (value - expected).abs() < 1e-3,
        "Expected ~{}, got {}",
        expected,
        value
    );
}

#[test]
fn sign_attribute_shared_aliases_and_repeated_solve() -> Result<()> {
    for reverse in [false, true] {
        let raw = variable(());
        let signed = raw.with_variable_data(|v| v.nonneg = true);
        assert_eq!(raw.id(), signed.id());
        let (lhs, rhs) = if reverse {
            (&signed, &raw)
        } else {
            (&raw, &signed)
        };
        let problem = Problem::minimize(lhs + rhs).subject_to([
            raw.ge(-1.0),
            signed.le(1.0),
            signed.ge(-1.0),
            raw.le(1.0),
        ]);
        for _ in 0..2 {
            let solution = solve(&problem, 0.0);
            for alias in [&raw, &signed] {
                assert!(alias.value(&solution)?.as_scalar()?.abs() < TOL);
            }
        }
    }
    Ok(())
}

#[test]
fn sign_attribute_opposite_aliases_across_objective_and_constraints() -> Result<()> {
    let raw = variable(());
    let positive = raw.with_variable_data(|v| v.nonneg = true);
    let negative = raw.with_variable_data(|v| v.nonpos = true);
    for (objective, constrained) in [(&positive, &negative), (&negative, &positive)] {
        for problem in [
            Problem::minimize(objective.clone()),
            Problem::maximize(objective.clone()),
        ] {
            let problem = problem.subject_to([constrained.ge(-1.0), constrained.le(1.0)]);
            let solution = solve(&problem, 0.0);
            for alias in [&raw, &positive, &negative] {
                assert!(alias.value(&solution)?.as_scalar()?.abs() < TOL);
            }
        }
    }
    Ok(())
}

#[test]
fn sign_attribute_unused_clone_does_not_constrain_problem() -> Result<()> {
    for nonnegative in [true, false] {
        let raw = variable(());
        let _unused = if nonnegative {
            raw.with_variable_data(|v| v.nonneg = true)
        } else {
            raw.with_variable_data(|v| v.nonpos = true)
        };
        let problem = if nonnegative {
            Problem::minimize(raw.clone())
        } else {
            Problem::maximize(raw.clone())
        };
        let problem = problem.subject_to([raw.ge(-1.0), raw.le(1.0)]);
        let expected = if nonnegative { -1.0 } else { 1.0 };
        let solution = solve(&problem, expected);
        assert!((raw.value(&solution)?.as_scalar()? - expected).abs() < TOL);
    }
    Ok(())
}

#[test]
fn constant_products_retain_signed_variable_dependencies() {
    let x = variable(());
    let zero = 0.0 * x.with_variable_data(|v| v.nonneg = true);
    let nonlinear_constant = abs(&constant(2.0));
    let product = &zero * &nonlinear_constant;
    let matrix_product = matmul(
        &promote(&zero, (1, 1)),
        &promote(&nonlinear_constant, (1, 1)),
    );
    for expression in [
        product.clone(),
        matrix_product.clone(),
        power(&product, 0.0),
        power(&matrix_product, 0.0),
    ] {
        assert_infeasible(Problem::minimize(sum(&expression)).subject_to([x.eq(-1.0)]));
    }
}

#[test]
fn weighted_constant_coefficients_retain_variable_bounds() {
    let x = variable(2);
    let signed = x.with_variable_data(|v| v.nonneg = true);
    for weights in [0.0 * &signed, 0.0 * &signed + ones(2)] {
        assert_eq!(weights.curvature(), Curvature::Constant);
        let problem = Problem::minimize(sum(&(weights * abs(&x))))
            .subject_to([x.eq(constant(vec![-1.0, 1.0]))]);
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
        assert!(solution.primal.is_none());
    }
}

#[test]
fn empty_slices_retain_operand_sign_bounds() {
    for nonnegative in [true, false] {
        let raw = variable(3);
        let (signed, forbidden) = if nonnegative {
            (raw.with_variable_data(|v| v.nonneg = true), -1.0)
        } else {
            (raw.with_variable_data(|v| v.nonpos = true), 1.0)
        };
        let solution = Problem::minimize(sum(&slice(&signed, 1, 1)))
            .subject_to([raw.eq(forbidden)])
            .solve()
            .unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
    }
}

#[test]
fn zeroth_power_retains_signed_variable_dependency() {
    let x = variable(());
    let expression = power(&x.with_variable_data(|v| v.nonneg = true), 0.0);
    assert_infeasible(Problem::minimize(expression).subject_to([x.eq(-1.0)]));
}
