/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Constant weights on nonlinear expressions.

use std::sync::Arc;

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use cvxrust::sparse::csc_from_triplets;
use nalgebra_sparse::CscMatrix;

use super::TOL;

fn assert_optimal(problem: Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("weighted problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = TOL);
    assert_abs_diff_eq!(
        problem
            .objective
            .expr()
            .value(&solution)
            .unwrap()
            .as_scalar()
            .unwrap(),
        expected,
        epsilon = TOL
    );
    solution
}

fn assert_fixed_sum(weighted: Expr, x: &Expr, target: Expr, expected: &[f64], maximize: bool) {
    assert_eq!(weighted.shape().size(), expected.len());
    let output = variable(weighted.shape());
    let builder = if maximize {
        Problem::maximize(sum(&output)).constraint(output.le(weighted.clone()))
    } else {
        Problem::minimize(sum(&output)).constraint(output.ge(weighted.clone()))
    };
    let solution = assert_optimal(
        builder.constraint(x.eq(target)).build(),
        expected.iter().sum(),
    );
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
        Expr::Mul(Arc::new(weight.clone()), Arc::new(expr.clone())),
        Expr::Mul(Arc::new(expr.clone()), Arc::new(weight.clone())),
    ]
}

#[test]
fn weighted_literals_scale_convex_and_concave_vectors() {
    let x = variable(2);
    assert_optimal(
        Problem::minimize(sum(&(2.0 * abs(&x))))
            .constraint(x.eq(1.0))
            .build(),
        4.0,
    );
    let magnitude = abs(&x);
    for (weighted, expected, maximize) in [
        (2.0 * &magnitude, [2.0, 4.0], false),
        (&magnitude * 2.0, [2.0, 4.0], false),
        (-2.0 * &magnitude, [-2.0, -4.0], true),
        (&magnitude * -2.0, [-2.0, -4.0], true),
        (0.0 * &magnitude, [0.0, 0.0], false),
        (&magnitude * 0.0, [0.0, 0.0], true),
        (&magnitude / 2.0, [0.5, 1.0], false),
        (&magnitude / -2.0, [-0.5, -1.0], true),
    ] {
        assert_eq!(weighted.shape(), x.shape());
        assert_fixed_sum(
            weighted,
            &x,
            constant_vec(vec![-1.0, 2.0]),
            &expected,
            maximize,
        );
    }

    let logarithm = log(&x);
    for (weighted, expected, maximize) in [
        (2.0 * &logarithm, [0.0, 2.0], true),
        (&logarithm * -2.0, [0.0, -2.0], false),
        (0.0 * &logarithm, [0.0, 0.0], true),
        (&logarithm / 2.0, [0.0, 0.5], true),
        (&logarithm / -2.0, [0.0, -0.5], false),
    ] {
        assert_fixed_sum(
            weighted,
            &x,
            constant_vec(vec![1.0, std::f64::consts::E]),
            &expected,
            maximize,
        );
    }
}

#[test]
fn weighted_dense_and_sparse_arrays_preserve_entries() {
    let x = variable(3);
    for (weights, expected, maximize) in [
        (constant_vec(vec![2.0, 0.0, 3.0]), [2.0, 0.0, 9.0], false),
        (
            constant_sparse(csc_from_triplets(
                3,
                1,
                vec![0, 1, 2],
                vec![0, 0, 0],
                vec![2.0, 3.0, 4.0],
            )),
            [2.0, 6.0, 12.0],
            false,
        ),
        (
            constant_vec(vec![-2.0, -3.0, -4.0]),
            [-2.0, -6.0, -12.0],
            true,
        ),
        (
            constant_sparse(csc_from_triplets(
                3,
                1,
                vec![0, 2],
                vec![0, 0],
                vec![-2.0, -3.0],
            )),
            [-2.0, 0.0, -9.0],
            true,
        ),
        (zeros(3), [0.0; 3], false),
        (constant_sparse(CscMatrix::zeros(3, 1)), [0.0; 3], true),
    ] {
        assert_fixed_sum(
            weights * abs(&x),
            &x,
            constant_vec(vec![-1.0, 2.0, -3.0]),
            &expected,
            maximize,
        );
    }

    for (weights, expected, maximize) in [
        (constant_vec(vec![2.0, 0.0, 3.0]), [0.0, 0.0, 6.0], true),
        (
            constant_sparse(csc_from_triplets(
                3,
                1,
                vec![0, 2],
                vec![0, 0],
                vec![-2.0, -3.0],
            )),
            [0.0, 0.0, -6.0],
            false,
        ),
    ] {
        assert_fixed_sum(
            weights * log(&x),
            &x,
            constant_vec(vec![1.0, std::f64::consts::E, 2.0_f64.exp()]),
            &expected,
            maximize,
        );
    }

    let matrix = variable((2, 3));
    for (weights, expected, maximize) in [
        (
            constant_matrix(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
            [1.0, 4.0, 9.0, 16.0, 25.0, 36.0],
            false,
        ),
        (
            constant_sparse(csc_from_triplets(
                2,
                3,
                vec![0, 1],
                vec![0, 2],
                vec![-2.0, -3.0],
            )),
            [-2.0, 0.0, 0.0, 0.0, 0.0, -18.0],
            true,
        ),
    ] {
        assert_fixed_sum(
            weights * abs(&matrix),
            &matrix,
            constant_matrix(vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0], 2, 3),
            &expected,
            maximize,
        );
    }
}

#[test]
fn weighted_rows_and_columns_broadcast_in_both_operand_orders() {
    let x = variable((2, 3));
    for (weights, expected, maximize) in [
        (
            constant_matrix(vec![2.0, 0.0, 3.0], 1, 3),
            [2.0, 4.0, 0.0, 0.0, 15.0, 18.0],
            false,
        ),
        (
            constant_matrix(vec![-2.0, 0.0, -3.0], 1, 3),
            [-2.0, -4.0, 0.0, 0.0, -15.0, -18.0],
            true,
        ),
        (
            constant_sparse(csc_from_triplets(2, 1, vec![0], vec![0], vec![-2.0])),
            [-2.0, 0.0, -6.0, 0.0, -10.0, 0.0],
            true,
        ),
    ] {
        for weighted in products_in_both_orders(&weights, &abs(&x)) {
            assert_eq!(weighted.shape(), x.shape());
            assert_fixed_sum(
                weighted,
                &x,
                constant_matrix(vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0], 2, 3),
                &expected,
                maximize,
            );
        }
    }

    let weights = constant_matrix(vec![1.0, 0.0, 2.0], 1, 3) + ones((1, 3));
    assert_fixed_sum(
        weights * abs(&x),
        &x,
        constant_matrix(vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0], 2, 3),
        &[2.0, 4.0, 3.0, 4.0, 15.0, 18.0],
        false,
    );
}

#[test]
fn weighted_scalar_nonlinear_expressions_broadcast() {
    let x = variable(2);
    for (weights, expected) in [
        (constant_vec(vec![2.0, 3.0]), vec![10.0, 15.0]),
        (promote(&constant(2.0), 3), vec![10.0, 10.0, 10.0]),
    ] {
        for weighted in products_in_both_orders(&weights, &norm2(&x)) {
            assert_eq!(weighted.shape(), weights.shape());
            assert_fixed_sum(weighted, &x, constant_vec(vec![3.0, 4.0]), &expected, false);
        }
    }
}

#[test]
fn weighted_nonlinear_constants_preserve_constraint_values() -> Result<()> {
    for (expression, expected, maximize_positive) in [
        (abs(&constant_vec(vec![-1.0, 2.0])), 8.0, false),
        (abs(&constant_matrix(vec![-1.0, 2.0], 1, 2)), 15.0, false),
        (
            log(&constant_vec(vec![1.0, std::f64::consts::E])),
            3.0,
            true,
        ),
        (norm2(&constant_vec(vec![3.0, 4.0])), 25.0, false),
    ] {
        for sign in [1.0, -1.0] {
            let weights = constant_vec(vec![2.0 * sign, 3.0 * sign]);
            for weighted in products_in_both_orders(&weights, &expression) {
                let bound = sum(&weighted);
                let z = variable(());
                let maximize = maximize_positive != (sign < 0.0);
                let builder = if maximize {
                    Problem::maximize(z.clone()).constraint(z.le(bound.clone()))
                } else {
                    Problem::minimize(z.clone()).constraint(z.ge(bound.clone()))
                };
                let solution = assert_optimal(builder.build(), expected * sign);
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
    let a = reshape(&constant_vec(vec![1.0, 2.0]), 2);
    let x = variable(3);
    let target = constant_vec(vec![-1.0, 2.0, -3.0]);
    for (weights, expected) in [
        (
            matmul(&a, &reshape(&constant_vec(vec![3.0, 4.0]), 2)),
            [11.0, 22.0, 33.0],
        ),
        (
            matmul(
                &a,
                &constant_matrix(vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 2, 3),
            ),
            [11.0, 34.0, 69.0],
        ),
    ] {
        for weighted in products_in_both_orders(&weights, &abs(&x)) {
            assert_fixed_sum(weighted, &x, target.clone(), &expected, false);
        }
    }
}

#[test]
fn weighted_l1_selects_the_lower_cost_simplex_vertex() {
    let x = variable(2);
    for maximize in [false, true] {
        let weights = if maximize {
            constant_vec(vec![-2.0, -3.0])
        } else {
            constant_vec(vec![2.0, 3.0])
        };
        let objective = sum(&(weights * abs(&x)));
        let builder = if maximize {
            Problem::maximize(objective)
        } else {
            Problem::minimize(objective)
        };
        let solution = assert_optimal(
            builder.subject_to([x.ge(0.0), sum(&x).eq(1.0)]).build(),
            if maximize { -2.0 } else { 2.0 },
        );
        let value = x.value(&solution).unwrap();
        assert_abs_diff_eq!(value[(0, 0)], 1.0, epsilon = TOL);
        assert_abs_diff_eq!(value[(1, 0)], 0.0, epsilon = TOL);
    }
}

#[test]
fn weighted_zero_entries_retain_nonlinear_domains() {
    let x = variable(2);
    for weights in [constant(0.0), zeros(2), constant_vec(vec![0.0, 2.0])] {
        let problem = Problem::maximize(sum(&(weights * log(&x))))
            .constraint(x.eq(constant_vec(vec![-1.0, 1.0])))
            .build();
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
        assert!(solution.primal.is_none());
    }
}

#[test]
fn weighted_constant_coefficients_retain_variable_bounds() {
    let x = variable(2);
    let signed = x.clone().nonneg();
    for weights in [0.0 * &signed, 0.0 * &signed + ones(2)] {
        assert_eq!(weights.curvature(), Curvature::Constant);
        let problem = Problem::minimize(sum(&(weights * abs(&x))))
            .constraint(x.eq(constant_vec(vec![-1.0, 1.0])))
            .build();
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
        assert!(solution.primal.is_none());
    }
}

#[test]
fn weighted_invalid_nonlinear_products_remain_not_dcp() {
    let x = variable(2);
    let y = variable(2).nonneg();
    for weighted in [
        constant_vec(vec![1.0, -1.0]) * abs(&x),
        constant_vec(vec![1.0, -1.0]) * log(&x),
        &x * &y,
        &y * abs(&x),
        0.0 * (&x * &x),
        zeros(2) * (&x * &x),
    ] {
        let problem = Problem::minimize(sum(&weighted)).build();
        assert!(!problem.is_dcp());
        assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
    }

    for maximize in [false, true] {
        assert_fixed_sum(
            constant_vec(vec![2.0, -3.0]) * &x,
            &x,
            constant_vec(vec![-1.0, 2.0]),
            &[-2.0, -6.0],
            maximize,
        );
    }
}
