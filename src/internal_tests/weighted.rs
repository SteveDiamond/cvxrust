/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::{TOL, solve};
use crate::expr::ExprKind;
use crate::prelude::*;
use crate::sparse::csc_from_triplets;
use approx::assert_abs_diff_eq;
use nalgebra::DMatrix;

fn assert_fixed_sum(weighted: Expr, x: &Expr, target: Expr, expected: &[f64], maximize: bool) {
    assert_eq!(weighted.shape().size(), expected.len());
    let output = variable(weighted.shape());
    let problem = if maximize {
        Problem::maximize(sum(&output)).subject_to([output.le(weighted.clone())])
    } else {
        Problem::minimize(sum(&output)).subject_to([output.ge(weighted.clone())])
    };
    let solution = solve(&problem.subject_to([x.eq(target)]), expected.iter().sum());
    let evaluated = weighted.value(&solution).unwrap();
    let solved = output.value(&solution).unwrap();
    let rows = weighted.shape().rows();
    for (index, &value) in expected.iter().enumerate() {
        assert_abs_diff_eq!(solved[(index % rows, index / rows)], value, epsilon = TOL);
        assert_abs_diff_eq!(
            evaluated[(index % rows, index / rows)],
            value,
            epsilon = TOL
        );
    }
}

fn products_in_both_orders(weight: &Expr, expr: &Expr) -> [Expr; 4] {
    [
        weight * expr,
        expr * weight,
        Expr::new(ExprKind::Mul(weight.clone(), expr.clone())),
        Expr::new(ExprKind::Mul(expr.clone(), weight.clone())),
    ]
}

#[test]
fn weighted_rows_and_columns_broadcast_in_both_operand_orders() {
    let x = variable((2, 3));
    for (weights, expected, maximize) in [
        (
            constant(DMatrix::from_vec(1, 3, vec![2.0, 0.0, 3.0])),
            [2.0, 4.0, 0.0, 0.0, 15.0, 18.0],
            false,
        ),
        (
            constant(DMatrix::from_vec(1, 3, vec![-2.0, 0.0, -3.0])),
            [-2.0, -4.0, 0.0, 0.0, -15.0, -18.0],
            true,
        ),
        (
            constant(csc_from_triplets(2, 1, vec![0], vec![0], vec![-2.0])),
            [-2.0, 0.0, -6.0, 0.0, -10.0, 0.0],
            true,
        ),
    ] {
        for weighted in products_in_both_orders(&weights, &abs(&x)) {
            assert_eq!(weighted.shape(), x.shape());
            assert_fixed_sum(
                weighted,
                &x,
                constant(DMatrix::from_vec(
                    2,
                    3,
                    vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0],
                )),
                &expected,
                maximize,
            );
        }
    }

    let weights = constant(DMatrix::from_vec(1, 3, vec![1.0, 0.0, 2.0])) + ones((1, 3));
    assert_fixed_sum(
        weights * abs(&x),
        &x,
        constant(DMatrix::from_vec(
            2,
            3,
            vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0],
        )),
        &[2.0, 4.0, 3.0, 4.0, 15.0, 18.0],
        false,
    );
}

#[test]
fn weighted_scalar_nonlinear_expressions_broadcast() {
    let x = variable(2);
    for (weights, expected) in [
        (constant(vec![2.0, 3.0]), vec![10.0, 15.0]),
        (promote(&constant(2.0), 3), vec![10.0, 10.0, 10.0]),
    ] {
        for weighted in products_in_both_orders(&weights, &norm2(&x)) {
            assert_eq!(weighted.shape(), weights.shape());
            assert_fixed_sum(weighted, &x, constant(vec![3.0, 4.0]), &expected, false);
        }
    }
}

#[test]
fn weighted_nonlinear_constants_preserve_constraint_values() -> Result<()> {
    for (expression, expected, maximize_positive) in [
        (abs(&constant(vec![-1.0, 2.0])), 8.0, false),
        (
            abs(&constant(DMatrix::from_vec(1, 2, vec![-1.0, 2.0]))),
            15.0,
            false,
        ),
        (log(&constant(vec![1.0, std::f64::consts::E])), 3.0, true),
        (norm2(&constant(vec![3.0, 4.0])), 25.0, false),
    ] {
        for sign in [1.0, -1.0] {
            let weights = constant(DMatrix::from_vec(2, 1, vec![2.0 * sign, 3.0 * sign]));
            for weighted in products_in_both_orders(&weights, &expression) {
                let bound = sum(&weighted);
                let z = variable(());
                let maximize = maximize_positive != (sign < 0.0);
                let problem = if maximize {
                    Problem::maximize(z.clone()).subject_to([z.le(bound.clone())])
                } else {
                    Problem::minimize(z.clone()).subject_to([z.ge(bound.clone())])
                };
                let solution = solve(&problem, expected * sign);
                assert_abs_diff_eq!(
                    z.value(&solution)?.as_scalar()?,
                    expected * sign,
                    epsilon = TOL
                );
                assert_abs_diff_eq!(
                    bound.value(&solution)?.as_scalar()?,
                    expected * sign,
                    epsilon = TOL
                );
            }
        }
    }
    Ok(())
}

#[test]
fn weighted_matmul_coefficients_preserve_vector_products() {
    let a = reshape(&constant(vec![1.0, 2.0]), 2);
    let x = variable(3);
    let target = constant(vec![-1.0, 2.0, -3.0]);
    for (weights, expected) in [
        (
            matmul(&a, &reshape(&constant(vec![3.0, 4.0]), 2)),
            [11.0, 22.0, 33.0],
        ),
        (
            matmul(
                &a,
                &constant(DMatrix::from_vec(2, 3, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0])),
            ),
            [11.0, 34.0, 69.0],
        ),
    ] {
        for weighted in products_in_both_orders(&weights, &abs(&x)) {
            assert_fixed_sum(weighted, &x, target.clone(), &expected, false);
        }
    }
}
