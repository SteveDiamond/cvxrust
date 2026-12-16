/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::{CooMatrix, CscMatrix};

#[test]
fn objectives_require_exactly_one_entry() {
    for objective in [
        variable(2),
        variable((usize::MAX, usize::MAX)),
        constant(vec![1.0, 2.0]),
        constant(DMatrix::from_vec(1, 2, vec![1.0, 2.0])),
        constant(DMatrix::from_vec(2, 2, vec![1.0; 4])),
        variable(0),
        constant(Vec::new()),
        constant(DMatrix::from_vec(1, 0, Vec::new())),
        constant(CscMatrix::zeros(0, 1)),
    ] {
        for problem in [
            Problem::minimize(objective.clone()),
            Problem::maximize(objective.clone()),
        ] {
            assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn solve_rejects_variables_with_more_than_two_axes() {
    let x = variable(vec![1, 1, 2]);
    for problem in [
        Problem::minimize(sum(&x)),
        Problem::minimize(sum_axis(&x, 2)),
        Problem::minimize(constant(0.0)).subject_to([sum(&x).eq(1.0)]),
    ] {
        assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn solve_rejects_targets_with_more_than_two_axes() {
    let x = variable(());
    for expr in [
        promote(&x, vec![1, 1, 2]),
        promote(&constant(3.0), vec![1, 1, 2]),
        reshape(&x, vec![1, 1, 1]),
        ones(vec![1, 1, 2]),
        zeros(vec![1, 1, 2]),
    ] {
        for problem in [
            Problem::minimize(sum(&expr)).subject_to([x.eq(3.0)]),
            Problem::minimize(x.clone()).subject_to([sum(&expr).eq(3.0)]),
        ] {
            assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn objective_size_is_checked_before_collecting_its_variables() {
    let expected = Problem::minimize(variable(2)).solve().unwrap_err();
    // The promotion determines the output size independently of its input.
    let invalid = variable(vec![1, 1, 2]);
    let objective = promote(&sum(&invalid), 2);
    let actual = Problem::minimize(objective).solve().unwrap_err();
    assert!(matches!(actual, CvxError::InvalidProblem(_)));
    assert_eq!(actual.to_string(), expected.to_string());
}

#[test]
fn objective_size_is_checked_before_constraints() {
    let objective = variable(2);
    let expected = Problem::minimize(objective.clone()).solve().unwrap_err();
    let invalid = variable(vec![1, 1, 2]);
    let actual = Problem::minimize(objective)
        .subject_to([sum(&invalid).eq(1.0)])
        .solve()
        .unwrap_err();
    assert!(matches!(actual, CvxError::InvalidProblem(_)));
    assert_eq!(actual.to_string(), expected.to_string());
}

#[test]
fn objective_size_is_checked_before_dcp() {
    for (shape, scalar) in [(Shape::scalar(), true), (Shape::vector(2), false)] {
        let problem = Problem::maximize(power(&variable(shape), 2.0));
        assert!(!problem.is_dcp());
        match problem.solve() {
            Err(CvxError::NotDcp(_)) if scalar => {}
            Err(CvxError::InvalidProblem(_)) if !scalar => {}
            result => panic!("unexpected result for scalar={scalar}: {result:?}"),
        }
    }
}

#[test]
fn scalar_objective_representations_preserve_values() -> Result<()> {
    for value in [-3.0, 0.0, 2.0] {
        for objective in [
            constant(value),
            reshape(&constant(value), 1),
            constant(DMatrix::from_vec(1, 1, vec![value])),
            constant(CscMatrix::from(
                &CooMatrix::try_from_triplets(1, 1, vec![0], vec![0], vec![value]).unwrap(),
            )),
        ] {
            for problem in [
                Problem::minimize(objective.clone()),
                Problem::maximize(objective.clone()),
            ] {
                let solution = problem.solve().unwrap();
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert_abs_diff_eq!(solution.value.unwrap(), value, epsilon = 1e-7);
                assert!(solution.primal(problem.objective().expr().id()).is_none());
            }
        }
    }
    for problem in [
        Problem::minimize(constant(CscMatrix::zeros(1, 1))),
        Problem::maximize(constant(CscMatrix::zeros(1, 1))),
    ] {
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 0.0, epsilon = 1e-7);
    }

    for (x, scalar) in [
        (variable(()), true),
        (variable(1), false),
        (variable((1, 1)), false),
    ] {
        let objective = 3.0 * &x + constant(7.0);
        for (problem, expected_dual) in [
            (Problem::minimize(objective.clone()), -3.0),
            (Problem::maximize(objective), 3.0),
        ] {
            let problem = problem.subject_to([x.eq(2.0)]);
            let solution = problem.solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_abs_diff_eq!(solution.value.unwrap(), 13.0, epsilon = 1e-7);
            let primal = solution.primal(x.id()).unwrap();
            let dual = problem.constraints()[0].dual_value(&solution)?;
            for value in [primal, dual] {
                if scalar {
                    assert!(matches!(value, Array::Scalar(_)));
                } else {
                    assert!(matches!(value, Array::Dense(m) if m.shape() == (1, 1)));
                }
            }
            assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-7);
            assert_abs_diff_eq!(dual.as_scalar()?, expected_dual, epsilon = 1e-7);
        }
    }
    Ok(())
}

#[test]
fn sparse_scalar_objectives_compose() -> Result<()> {
    let x = variable(2);
    let scalar = constant(CscMatrix::from(
        &CooMatrix::try_from_triplets(1, 1, vec![0], vec![0], vec![2.0]).unwrap(),
    ));
    for (objective, expected) in [
        (sum(&(&x + &scalar)), 6.0),
        (quad_over_lin(&x, &scalar), 1.0),
    ] {
        for problem in [
            Problem::minimize(objective.clone()).subject_to([x.eq(1.0)]),
            Problem::maximize(-&objective).subject_to([x.eq(1.0)]),
        ] {
            let solution = problem.solve().unwrap();
            assert_eq!(solution.status, SolveStatus::Optimal);
            let expected = if problem.objective().is_minimize() {
                expected
            } else {
                -expected
            };
            assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
            assert_abs_diff_eq!(
                problem.objective().expr().value(&solution)?.as_scalar()?,
                expected,
                epsilon = 1e-7
            );
        }
    }
    Ok(())
}

#[test]
fn vector_matrix_objectives_preserve_vector_results() {
    let x = variable(1);
    let y = variable((1, 2));
    let row = constant(DMatrix::from_vec(1, 2, vec![2.0, 3.0]));
    let sparse_row = constant(CscMatrix::from(
        &CooMatrix::try_from_triplets(1, 2, vec![0, 0], vec![0, 1], vec![2.0, 3.0]).unwrap(),
    ));
    for (product, constraint) in [
        (matmul(&x, &row), x.eq(2.0)),
        (matmul(&x, &sparse_row), x.eq(2.0)),
        (matmul(&reshape(&constant(2.0), 1), &y), y.eq(row)),
    ] {
        assert_eq!(product.shape(), Shape::vector(2));
        let objective = sum_axis(&product, 0);
        assert_eq!(objective.shape(), Shape::scalar());
        for problem in [
            Problem::minimize(objective.clone()),
            Problem::maximize(objective.clone()),
        ] {
            let solution = problem.subject_to([constraint.clone()]).solve().unwrap();
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_abs_diff_eq!(solution.value.unwrap(), 10.0, epsilon = 1e-7);
            let Array::Dense(values) = product.value(&solution).unwrap() else {
                panic!("vector product must use column storage");
            };
            assert_eq!(values.shape(), (2, 1));
            assert_abs_diff_eq!(values[(0, 0)], 4.0, epsilon = 1e-7);
            assert_abs_diff_eq!(values[(1, 0)], 6.0, epsilon = 1e-7);
        }
    }
}
