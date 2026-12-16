/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Constant products, matrix-product signs, and retained domains.

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;

use super::{TOL, assert_infeasible};

fn assert_optimal(problem: Problem, expected: f64) {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("product problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = TOL);
    assert_abs_diff_eq!(
        problem
            .objective()
            .expr()
            .value(&solution)
            .unwrap()
            .as_scalar()
            .unwrap(),
        expected,
        epsilon = TOL
    );
}

#[test]
fn nonlinear_constant_matmul_preserves_signed_values() {
    for entries in [[0.0, 0.0], [-1.0, 2.0]] {
        let values = abs(&constant(DMatrix::from_vec(2, 1, entries.to_vec())));
        for weights in [[-2.0, -3.0], [2.0, -3.0], [2.0, 3.0]] {
            let row = constant(DMatrix::from_vec(1, 2, weights.to_vec()));
            let expected = weights[0] * entries[0].abs() + weights[1] * entries[1].abs();
            for expression in [
                matmul(&row, &values),
                matmul(&transpose(&values), &transpose(&row)),
            ] {
                let bound = sum(&expression);
                let z = variable(());
                assert_optimal(
                    Problem::minimize(z.clone()).subject_to([z.ge(bound.clone())]),
                    expected,
                );
                assert_optimal(
                    Problem::maximize(z.clone()).subject_to([z.le(bound)]),
                    expected,
                );
            }
        }
    }
}

#[test]
fn zeroth_power_of_nonlinear_constant_products() {
    let a = abs(&constant(2.0));
    let b = abs(&constant(3.0));
    let vector = reshape(&constant(vec![-2.0, 3.0]), 2);
    let products = [
        &a * &b,
        matmul(&promote(&a, (1, 1)), &promote(&b, (1, 1))),
        abs(&vector) * abs(&vector),
    ];
    for product in products {
        let expression = power(&product, 0.0);
        assert_eq!(expression.shape(), product.shape());
        let expected = expression.shape().size() as f64;
        let objective = if expression.shape().is_vector() {
            sum(&diag(&expression))
        } else {
            sum(&expression)
        };
        assert_optimal(Problem::minimize(objective.clone()), expected);
        assert_optimal(Problem::maximize(objective), expected);
    }
}

#[test]
fn zeroth_power_of_corrected_quadratic_products() {
    let x = constant(vec![1.0, 1.0]);
    for entries in [vec![1.0, 0.0, 0.0, -1e-16], vec![1.0, 0.0, 1e-12, 1.0]] {
        let q = quad_form(&x, &constant(DMatrix::from_vec(2, 2, entries)));
        let expression = power(&(&q * &q), 0.0);
        assert_optimal(Problem::minimize(expression.clone()), 1.0);
        assert_optimal(Problem::maximize(expression), 1.0);
    }
}

#[test]
fn nonlinear_constant_matmul_preserves_vector_operands_and_results() {
    let vector = abs(&reshape(&constant(vec![-2.0, 3.0]), 2));
    let x = variable(2);
    let matrix = variable((2, 3));
    let shifted = &x + constant(1.0);
    for (expression, variable, fixed, expected) in [
        (
            matmul(&vector, &shifted),
            x.clone(),
            constant(vec![1.0, 4.0]),
            vec![19.0],
        ),
        (
            matmul(&shifted, &vector),
            x.clone(),
            constant(vec![1.0, 4.0]),
            vec![19.0],
        ),
        (
            matmul(&vector, &(&matrix + constant(1.0))),
            matrix,
            constant(DMatrix::from_vec(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0])),
            vec![19.0, 24.0, 29.0],
        ),
        (
            matmul(
                &shifted,
                &abs(&constant(DMatrix::from_vec(
                    2,
                    3,
                    vec![-2.0, 3.0, -4.0, 5.0, -6.0, 7.0],
                ))),
            ),
            x.clone(),
            constant(vec![1.0, 4.0]),
            vec![19.0, 33.0, 47.0],
        ),
        (
            matmul(
                &abs(&constant(DMatrix::from_vec(
                    3,
                    2,
                    vec![-2.0, 3.0, -4.0, 5.0, -6.0, 7.0],
                ))),
                &shifted,
            ),
            x,
            constant(vec![1.0, 4.0]),
            vec![29.0, 36.0, 43.0],
        ),
    ] {
        let objective = if expression.shape().is_vector() {
            sum(&diag(&expression))
        } else {
            expression.clone()
        };
        let problem = Problem::minimize(objective).subject_to([variable.eq(fixed)]);
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(
            solution.value.unwrap(),
            expected.iter().sum::<f64>(),
            epsilon = TOL
        );
        let actual = expression.value(&solution).unwrap();
        for (i, expected) in expected.into_iter().enumerate() {
            assert_abs_diff_eq!(actual[(i, 0)], expected, epsilon = TOL);
        }
    }
}

#[test]
fn negative_matmul_weights_reverse_nonlinear_curvature() {
    let x = variable((2, 1));
    let weights = constant(DMatrix::from_vec(1, 2, vec![-2.0, -3.0]));
    for (operand, target, expected, maximize) in [
        (abs(&x), constant(vec![-1.0, 2.0]), -8.0, true),
        (
            log(&x),
            constant(vec![1.0, std::f64::consts::E]),
            -3.0,
            false,
        ),
    ] {
        for expression in [
            matmul(&weights, &operand),
            matmul(&transpose(&operand), &transpose(&weights)),
        ] {
            let bound = sum(&expression);
            let z = variable(());
            let problem = if maximize {
                Problem::maximize(z.clone()).subject_to([z.le(bound.clone())])
            } else {
                Problem::minimize(z.clone()).subject_to([z.ge(bound.clone())])
            };
            assert_optimal(problem.subject_to([x.eq(target.clone())]), expected);

            let invalid = if maximize {
                Problem::minimize(bound)
            } else {
                Problem::maximize(bound)
            };
            assert!(!invalid.is_dcp());
            assert!(matches!(invalid.solve(), Err(CvxError::NotDcp(_))));
        }
    }
}

#[test]
fn mixed_sign_matmul_weights_require_affine_operands() {
    let x = variable((2, 1));
    let weights = constant(DMatrix::from_vec(1, 2, vec![2.0, -3.0]));
    for operand in [abs(&x), log(&x)] {
        for expression in [
            matmul(&weights, &operand),
            matmul(&transpose(&operand), &transpose(&weights)),
        ] {
            for problem in [
                Problem::minimize(sum(&expression)),
                Problem::maximize(sum(&expression)),
            ] {
                assert!(!problem.is_dcp());
                assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
            }
        }
    }
    for expression in [
        matmul(&weights, &x),
        matmul(&transpose(&x), &transpose(&weights)),
    ] {
        for problem in [
            Problem::minimize(sum(&expression)),
            Problem::maximize(sum(&expression)),
        ] {
            assert_optimal(problem.subject_to([x.eq(constant(vec![-1.0, 2.0]))]), -8.0);
        }
    }
}

#[test]
fn constant_products_retain_hidden_nonlinear_domains() {
    for invalid in [
        log(&constant(-1.0)),
        quad_over_lin(&constant(1.0), &constant(-1.0)),
        entropy(&constant(-1.0)),
    ] {
        let nonlinear_constant = abs(&constant(2.0));
        let product = &invalid * &nonlinear_constant;
        let matrix_product = matmul(
            &promote(&invalid, (1, 1)),
            &promote(&nonlinear_constant, (1, 1)),
        );
        for expression in [
            power(&invalid, 0.0),
            0.0 * &invalid,
            &invalid * 0.0,
            power(&product, 0.0),
            power(&matrix_product, 0.0),
        ] {
            assert_infeasible(Problem::minimize(sum(&expression)));
        }
    }
}

#[test]
fn invalid_constants_with_signed_variables_remain_infeasible() {
    let x = VariableBuilder::new(()).nonneg().build();
    let invalid = log(&constant(-1.0));
    for expression in [&invalid + &x, &x + &invalid] {
        for hidden in [power(&expression, 0.0), 0.0 * &expression] {
            assert_infeasible(Problem::minimize(hidden).subject_to([x.eq(1.0)]));
        }
    }
}
