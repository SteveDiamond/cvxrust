/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::{DMatrix, DVector};
use nalgebra_sparse::CscMatrix;

fn diagonal(values: &[f64]) -> DMatrix<f64> {
    DMatrix::from_diagonal(&DVector::from_column_slice(values))
}

fn representations(matrix: DMatrix<f64>) -> [Expr; 2] {
    [constant(CscMatrix::from(&matrix)), constant(matrix)]
}

fn solve(problem: Problem, expected: f64) -> Solution {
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

#[test]
fn singular_diagonal_objectives() {
    for sign in [1.0, -1.0] {
        for p in representations(diagonal(&[sign, 0.0])) {
            let x = variable(2);
            let q = quad_form(&x, &p);
            assert_eq!(
                q.curvature(),
                if sign > 0.0 {
                    Curvature::Convex
                } else {
                    Curvature::Concave
                }
            );
            assert_eq!(
                q.sign(),
                if sign > 0.0 {
                    Sign::Nonnegative
                } else {
                    Sign::Nonpositive
                }
            );
            let problem = if sign > 0.0 {
                Problem::minimize(q)
            } else {
                Problem::maximize(q)
            };
            let solution = solve(problem.subject_to([x.ge(1.0)]), sign);
            let values = x.value(&solution).unwrap();
            assert_abs_diff_eq!(values[(0, 0)], 1.0, epsilon = 1e-5);
            assert!(values[(1, 0)] >= 1.0 - 1e-5);
        }
    }
}

#[test]
fn rank_one_objectives_constraints_and_composition() -> Result<()> {
    for sign in [1.0, -1.0] {
        for p in representations(DMatrix::from_element(2, 2, sign)) {
            let x = variable(2);
            let q = quad_form(&x, &p);
            let problem = if sign > 0.0 {
                Problem::minimize(q.clone())
            } else {
                Problem::maximize(q.clone())
            };
            solve(problem.subject_to([x.ge(1.0)]), 4.0 * sign);

            let bound = if sign > 0.0 { q.le(4.0) } else { q.ge(-4.0) };
            let solution = solve(
                Problem::maximize(sum(&x)).subject_to([bound, x.ge(0.0)]),
                2.0,
            );
            assert_abs_diff_eq!(q.value(&solution)?.as_scalar()?, 4.0 * sign, epsilon = 1e-5);

            let (problem, expected) = if sign > 0.0 {
                (Problem::minimize(maximum([q.clone(), constant(1.0)])), 4.0)
            } else {
                (Problem::maximize(log(&(q + constant(10.0)))), 6.0_f64.ln())
            };
            solve(problem.subject_to([x.ge(1.0)]), expected);
        }
    }
    Ok(())
}

#[test]
fn singular_gram_cone_constraints() -> Result<()> {
    let a = DMatrix::from_row_slice(2, 3, &[4.0, -1.0, 2.0, -1.0, 5.0, 4.0]);
    let matrix = a.transpose() * a;
    let expected = 1.0 / 1108.0_f64.sqrt();
    for sign in [1.0, -1.0] {
        for p in representations(&matrix * sign) {
            let t = variable(());
            let z = vstack(vec![4.0 * &t, 4.0 * &t, 3.0 * &t]);
            let q = quad_form(&z, &p);
            let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
            let solution = solve(Problem::maximize(t.clone()).subject_to([bound]), expected);
            assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, expected, epsilon = 1e-5);
            assert_abs_diff_eq!(q.value(&solution)?.as_scalar()?, sign, epsilon = 1e-5);
        }
    }
    Ok(())
}

#[test]
fn singular_affine_maps_and_multiple_variables() -> Result<()> {
    for sign in [1.0, -1.0] {
        for p in representations(diagonal(&[sign, 2.0 * sign, 0.0])) {
            let u = variable(());
            let v = variable(());
            let a = constant(DMatrix::from_row_slice(
                3,
                2,
                &[1.0, 1.0, 1.0, -1.0, 2.0, 0.0],
            ));
            let z = matmul(&a, &vstack(vec![u.clone(), v.clone()])) + constant(vec![1.0, 2.0, 1.0]);
            let q = quad_form(&z, &p);
            // For positive P: (u + v + 1)^2 + 2*(u - v + 2)^2 - 2*u.
            let objective = &q - 2.0 * sign * &u;
            let problem = if sign > 0.0 {
                Problem::minimize(objective)
            } else {
                Problem::maximize(objective)
            };
            let solution = solve(problem, sign * 21.0 / 8.0);
            assert_abs_diff_eq!(u.value(&solution)?.as_scalar()?, -9.0 / 8.0, epsilon = 1e-5);
            assert_abs_diff_eq!(v.value(&solution)?.as_scalar()?, 5.0 / 8.0, epsilon = 1e-5);

            let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
            solve(
                Problem::maximize(u.clone()).subject_to([bound]),
                -1.5 + (3.0_f64 / 8.0).sqrt(),
            );
        }
    }
    Ok(())
}

#[test]
fn singular_constant_arguments() {
    for sign in [1.0, -1.0] {
        for p in representations(DMatrix::from_element(2, 2, sign)) {
            let q = quad_form(&constant(vec![1.0, 2.0]), &p);
            let problem = if sign > 0.0 {
                Problem::minimize(q)
            } else {
                Problem::maximize(q)
            };
            assert!(problem.variables().is_empty());
            let id = problem.objective().expr().id();
            let solution = solve(problem, 9.0 * sign);
            assert!(solution.primal(id).is_none());
        }
    }
}

#[test]
fn sparse_identity_and_one_by_one_matrices() {
    for n in [1, 2] {
        for sign in [1.0, -1.0] {
            let p = constant(CscMatrix::from(&(DMatrix::identity(n, n) * sign)));
            let x = variable(n);
            let q = quad_form(&x, &p);
            let problem = if sign > 0.0 {
                Problem::minimize(q.clone())
            } else {
                Problem::maximize(q.clone())
            };
            solve(problem.subject_to([x.ge(1.0)]), n as f64 * sign);

            let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
            solve(
                Problem::maximize(sum(&x)).subject_to([bound]),
                (n as f64).sqrt(),
            );
        }
    }
}

#[test]
fn small_positive_directions_remain_active() -> Result<()> {
    for p in representations(diagonal(&[1.0, 1e-18, 0.0])) {
        let x = variable(());
        let z = vstack(vec![constant(0.0), 1e9 * &x, constant(0.0)]);
        let q = quad_form(&z, &p);
        let solution = solve(
            Problem::minimize(&q - 2.0 * &x).subject_to([x.ge(0.0), x.le(2.0)]),
            -1.0,
        );
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-5);
        let solution = solve(Problem::maximize(x.clone()).subject_to([q.le(1.0)]), 1.0);
        assert_abs_diff_eq!(q.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-5);
    }
    Ok(())
}

#[test]
fn definiteness_tolerance_scales_with_the_matrix() {
    for scale in [1e-12, 1.0, 1e12] {
        for sign in [1.0, -1.0] {
            for (negative, accepted) in [(1e-15, true), (1e-12, false)] {
                let matrix = diagonal(&[sign * scale, -sign * scale * negative]);
                for p in representations(matrix) {
                    let x = variable(2);
                    let q = quad_form(&x, &p);
                    let problem = if sign > 0.0 {
                        Problem::minimize(q)
                    } else {
                        Problem::maximize(q)
                    };
                    assert_eq!(problem.is_dcp(), accepted);
                    if !accepted {
                        assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_matrices_are_rejected_before_solving() {
    let x = variable(2);
    let mut matrices = vec![variable((2, 2))];
    for matrix in [
        diagonal(&[1.0, -1.0]),
        DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 0.0, 1.0]),
        diagonal(&[1.0, f64::NAN]),
        diagonal(&[1.0, f64::INFINITY]),
    ] {
        matrices.extend(representations(matrix));
    }
    for p in matrices {
        let q = quad_form(&x, &p);
        for problem in [Problem::minimize(q.clone()), Problem::maximize(q)] {
            assert!(!problem.is_dcp());
            assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
        }
    }
}
