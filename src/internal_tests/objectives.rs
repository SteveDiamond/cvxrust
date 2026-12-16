/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use crate::expr::ExprKind;
use crate::prelude::*;
use crate::sparse::csc_from_triplets;
use approx::assert_abs_diff_eq;
use nalgebra::DMatrix;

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
fn direct_arithmetic_objectives_broadcast_scalar_constants() {
    let x = variable(2);
    for scalar in [
        constant(2.0),
        constant(DMatrix::from_vec(1, 1, vec![2.0])),
        constant(csc_from_triplets(1, 1, vec![0], vec![0], vec![2.0])),
    ] {
        for (a, b) in [(x.clone(), scalar.clone()), (scalar, x.clone())] {
            for (expr, expected) in [
                (Expr::new(ExprKind::Add(a.clone(), b.clone())), 6.0),
                (Expr::new(ExprKind::Mul(a.clone(), b.clone())), 4.0),
            ] {
                for problem in [
                    Problem::minimize(sum(&expr)).subject_to([x.eq(1.0)]),
                    Problem::maximize(sum(&expr)).subject_to([x.eq(1.0)]),
                ] {
                    let solution = problem.solve().unwrap();
                    assert_eq!(solution.status, SolveStatus::Optimal);
                    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
                }
            }
        }
    }
}

#[test]
fn direct_extrema_objectives_broadcast_in_both_operand_orders() {
    let x = variable(2);
    for scalar in [
        constant(1.0),
        constant(DMatrix::from_vec(1, 1, vec![1.0])),
        constant(csc_from_triplets(1, 1, vec![0], vec![0], vec![1.0])),
    ] {
        for args in [vec![x.clone(), scalar.clone()], vec![scalar, x.clone()]] {
            for (expr, minimize, expected) in [
                (Expr::new(ExprKind::Maximum(args.clone())), true, 4.0),
                (Expr::new(ExprKind::Minimum(args)), false, -1.0),
            ] {
                assert_eq!(expr.shape(), Shape::vector(2));
                let problem = if minimize {
                    Problem::minimize(sum(&expr))
                } else {
                    Problem::maximize(sum(&expr))
                };
                let solution = problem
                    .subject_to([x.eq(constant(vec![-2.0, 3.0]))])
                    .solve()
                    .unwrap();
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
                assert!(matches!(
                    Problem::minimize(expr).solve(),
                    Err(CvxError::InvalidProblem(_))
                ));
            }
        }
    }
}

#[test]
fn direct_extrema_objectives_broadcast_rows_and_columns() {
    let x = variable((2, 2));
    let args = vec![
        x.clone(),
        constant(DMatrix::from_vec(1, 2, vec![1.0, 2.0])),
        constant(DMatrix::from_vec(2, 1, vec![-1.0, 2.0])),
    ];
    for (problem, expected) in [
        (
            Problem::minimize(sum(&Expr::new(ExprKind::Maximum(args.clone())))),
            10.0,
        ),
        (
            Problem::maximize(sum(&Expr::new(ExprKind::Minimum(args)))),
            -7.0,
        ),
    ] {
        let solution = problem
            .subject_to([x.eq(constant(DMatrix::from_vec(
                2,
                2,
                vec![-2.0, 4.0, 3.0, -5.0],
            )))])
            .solve()
            .unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
    }
}
