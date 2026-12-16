/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Constant weights on nonlinear expressions.

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::{CooMatrix, CscMatrix};

use super::{TOL, assert_infeasible};

fn assert_optimal(problem: Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("weighted problem should solve");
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
    solution
}

fn assert_fixed_sum(weighted: Expr, x: &Expr, target: Expr, expected: &[f64], maximize: bool) {
    assert_eq!(weighted.shape().size(), expected.len());
    let output = variable(weighted.shape());
    let problem = if maximize {
        Problem::maximize(sum(&output)).subject_to([output.le(weighted.clone())])
    } else {
        Problem::minimize(sum(&output)).subject_to([output.ge(weighted.clone())])
    };
    let solution = assert_optimal(problem.subject_to([x.eq(target)]), expected.iter().sum());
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

#[test]
fn weighted_literals_scale_convex_and_concave_vectors() {
    let x = variable(2);
    assert_optimal(
        Problem::minimize(sum(&(2.0 * abs(&x)))).subject_to([x.eq(1.0)]),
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
        assert_fixed_sum(weighted, &x, constant(vec![-1.0, 2.0]), &expected, maximize);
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
            constant(vec![1.0, std::f64::consts::E]),
            &expected,
            maximize,
        );
    }
}

#[test]
fn weighted_dense_and_sparse_arrays_preserve_entries() {
    let x = variable(3);
    for (weights, expected, maximize) in [
        (constant(vec![2.0, 0.0, 3.0]), [2.0, 0.0, 9.0], false),
        (
            constant(CscMatrix::from(
                &CooMatrix::try_from_triplets(
                    3,
                    1,
                    vec![0, 1, 2],
                    vec![0, 0, 0],
                    vec![2.0, 3.0, 4.0],
                )
                .unwrap(),
            )),
            [2.0, 6.0, 12.0],
            false,
        ),
        (constant(vec![-2.0, -3.0, -4.0]), [-2.0, -6.0, -12.0], true),
        (
            constant(CscMatrix::from(
                &CooMatrix::try_from_triplets(3, 1, vec![0, 2], vec![0, 0], vec![-2.0, -3.0])
                    .unwrap(),
            )),
            [-2.0, 0.0, -9.0],
            true,
        ),
        (zeros(3), [0.0; 3], false),
        (constant(CscMatrix::zeros(3, 1)), [0.0; 3], true),
    ] {
        assert_fixed_sum(
            weights * abs(&x),
            &x,
            constant(vec![-1.0, 2.0, -3.0]),
            &expected,
            maximize,
        );
    }

    for (weights, expected, maximize) in [
        (constant(vec![2.0, 0.0, 3.0]), [0.0, 0.0, 6.0], true),
        (
            constant(CscMatrix::from(
                &CooMatrix::try_from_triplets(3, 1, vec![0, 2], vec![0, 0], vec![-2.0, -3.0])
                    .unwrap(),
            )),
            [0.0, 0.0, -6.0],
            false,
        ),
    ] {
        assert_fixed_sum(
            weights * log(&x),
            &x,
            constant(vec![1.0, std::f64::consts::E, 2.0_f64.exp()]),
            &expected,
            maximize,
        );
    }

    let matrix = variable((2, 3));
    for (weights, expected, maximize) in [
        (
            constant(DMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            [1.0, 4.0, 9.0, 16.0, 25.0, 36.0],
            false,
        ),
        (
            constant(CscMatrix::from(
                &CooMatrix::try_from_triplets(2, 3, vec![0, 1], vec![0, 2], vec![-2.0, -3.0])
                    .unwrap(),
            )),
            [-2.0, 0.0, 0.0, 0.0, 0.0, -18.0],
            true,
        ),
    ] {
        assert_fixed_sum(
            weights * abs(&matrix),
            &matrix,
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

#[test]
fn weighted_l1_selects_the_lower_cost_simplex_vertex() {
    let x = variable(2);
    for maximize in [false, true] {
        let weights = if maximize {
            constant(vec![-2.0, -3.0])
        } else {
            constant(vec![2.0, 3.0])
        };
        let objective = sum(&(weights * abs(&x)));
        let problem = if maximize {
            Problem::maximize(objective)
        } else {
            Problem::minimize(objective)
        };
        let solution = assert_optimal(
            problem.subject_to([x.ge(0.0), sum(&x).eq(1.0)]),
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
    for weights in [constant(0.0), zeros(2), constant(vec![0.0, 2.0])] {
        let problem = Problem::maximize(sum(&(weights * log(&x))))
            .subject_to([x.eq(constant(vec![-1.0, 1.0]))]);
        assert_infeasible(problem);
    }
}

#[test]
fn weighted_invalid_nonlinear_products_remain_not_dcp() {
    let x = variable(2);
    let y = VariableBuilder::new(2).nonneg().build();
    for weighted in [
        constant(vec![1.0, -1.0]) * abs(&x),
        constant(vec![1.0, -1.0]) * log(&x),
        &x * &y,
        &y * abs(&x),
        0.0 * (&x * &x),
        zeros(2) * (&x * &x),
    ] {
        let problem = Problem::minimize(sum(&weighted));
        assert!(!problem.is_dcp());
        assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
    }

    for maximize in [false, true] {
        assert_fixed_sum(
            constant(vec![2.0, -3.0]) * &x,
            &x,
            constant(vec![-1.0, 2.0]),
            &[-2.0, -6.0],
            maximize,
        );
    }
}
