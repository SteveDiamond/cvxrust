/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Elementwise division by constant arrays.

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::{CooMatrix, CscMatrix};

use super::TOL;

fn assert_division_values(
    quotient: Expr,
    x: &Expr,
    target: Expr,
    expected: &[f64],
    maximize: bool,
) {
    assert_eq!(quotient.shape().size(), expected.len());
    let output = variable(quotient.shape());
    let problem = if maximize {
        Problem::maximize(sum(&output)).subject_to([output.le(quotient.clone())])
    } else {
        Problem::minimize(sum(&output)).subject_to([output.ge(quotient.clone())])
    };
    let problem = problem.subject_to([x.eq(target)]);
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("division problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(
        solution.value.unwrap(),
        expected.iter().sum::<f64>(),
        epsilon = TOL
    );
    let evaluated = quotient.value(&solution).unwrap();
    let solved = output.value(&solution).unwrap();
    let rows = quotient.shape().rows();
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
fn division_arrays_scale_convex_and_concave_entries() {
    let x = variable(3);
    for sign in [1.0, -1.0] {
        let entries = vec![2.0 * sign, 3.0 * sign, 4.0 * sign];
        for denominator in [
            constant(entries.clone()),
            constant(CscMatrix::from(
                &CooMatrix::try_from_triplets(3, 1, vec![0, 1, 2], vec![0, 0, 0], entries).unwrap(),
            )),
        ] {
            assert_division_values(
                abs(&x) / &denominator,
                &x,
                constant(vec![-2.0, 6.0, -12.0]),
                &[sign, 2.0 * sign, 3.0 * sign],
                sign < 0.0,
            );
            assert_division_values(
                log(&x) / &denominator,
                &x,
                constant(vec![std::f64::consts::E, 2.0_f64.exp(), 3.0_f64.exp()]),
                &[0.5 * sign, (2.0 / 3.0) * sign, 0.75 * sign],
                sign > 0.0,
            );
        }
    }
}

#[test]
fn division_broadcasts_scalars_rows_and_columns() {
    let x = variable((2, 3));
    for (denominator, expected) in [
        (constant(2.0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (
            constant(DMatrix::from_vec(1, 3, vec![1.0, 3.0, 4.0])) + ones((1, 3)),
            [1.0, 2.0, 1.5, 2.0, 2.0, 2.4],
        ),
        (
            constant(DMatrix::from_vec(2, 1, vec![2.0, 4.0])),
            [1.0, 1.0, 3.0, 2.0, 5.0, 3.0],
        ),
    ] {
        let quotient = abs(&x) / denominator;
        assert_eq!(quotient.shape(), x.shape());
        assert_division_values(
            quotient,
            &x,
            constant(DMatrix::from_vec(
                2,
                3,
                vec![2.0, -4.0, 6.0, -8.0, 10.0, -12.0],
            )),
            &expected,
            false,
        );
    }

    let vector = variable(2);
    let denominator = reshape(&constant(vec![2.0, 5.0]), 2);
    let quotient = norm2(&vector) / denominator;
    assert_eq!(quotient.shape(), Shape::vector(2));
    assert_division_values(
        quotient,
        &vector,
        constant(vec![3.0, 4.0]),
        &[2.5, 1.0],
        false,
    );
}

#[test]
fn division_nonlinear_constants_preserve_constraint_values() -> Result<()> {
    for (expression, expected, maximize_positive) in [
        (abs(&constant(vec![-2.0, 6.0])), 3.0, false),
        (
            abs(&constant(DMatrix::from_vec(1, 2, vec![-2.0, 6.0]))),
            20.0 / 3.0,
            false,
        ),
        (
            log(&constant(vec![2.0_f64.exp(), 3.0_f64.exp()])),
            2.0,
            true,
        ),
        (norm2(&constant(vec![3.0, 4.0])), 25.0 / 6.0, false),
    ] {
        for sign in [1.0, -1.0] {
            let column = constant(DMatrix::from_vec(2, 1, vec![2.0 * sign, 3.0 * sign]));
            let quotient = &expression / column;
            let bound = sum(&quotient);
            let z = variable(());
            let maximize = maximize_positive != (sign < 0.0);
            let problem = if maximize {
                Problem::maximize(z.clone()).subject_to([z.le(bound.clone())])
            } else {
                Problem::minimize(z.clone()).subject_to([z.ge(bound.clone())])
            };
            assert!(problem.is_dcp());
            let solution = problem.solve().expect("division problem should solve");
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_abs_diff_eq!(solution.value.unwrap(), expected * sign, epsilon = TOL);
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
    Ok(())
}

#[test]
fn division_weights_select_the_lower_cost_simplex_vertex() {
    let x = variable(2);
    for sign in [1.0, -1.0] {
        let quotient = abs(&x) / constant(vec![2.0 * sign, 4.0 * sign]);
        let problem = if sign > 0.0 {
            Problem::minimize(sum(&quotient))
        } else {
            Problem::maximize(sum(&quotient))
        };
        let problem = problem.subject_to([x.ge(0.0), sum(&x).eq(1.0)]);
        assert!(problem.is_dcp());
        let solution = problem.solve().expect("division problem should solve");
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 0.25 * sign, epsilon = TOL);
        let value = x.value(&solution).unwrap();
        assert_abs_diff_eq!(value[(0, 0)], 0.0, epsilon = TOL);
        assert_abs_diff_eq!(value[(1, 0)], 1.0, epsilon = TOL);
    }
}

#[test]
fn division_mixed_signs_allow_affine_but_reject_nonlinear_expressions() {
    let x = variable(2);
    let denominator = constant(vec![2.0, -4.0]);
    for maximize in [false, true] {
        assert_division_values(
            &x / &denominator,
            &x,
            constant(vec![-2.0, 12.0]),
            &[-1.0, -3.0],
            maximize,
        );
    }
    for quotient in [abs(&x) / &denominator, log(&x) / &denominator] {
        let problem = Problem::minimize(sum(&quotient));
        assert!(!problem.is_dcp());
        assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
    }
}
