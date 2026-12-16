/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Power domains, monotone compositions, and explicit constraint duals.

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;

use super::{TOL, assert_infeasible};

fn assert_optimal(problem: Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("power problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = TOL);
    solution
}

#[test]
fn power_scalar_domains() -> Result<()> {
    let x = variable(());
    for p in [1.5, 3.0, 5.0] {
        assert_infeasible(Problem::minimize(power(&x, p)).subject_to([x.eq(-2.0)]));
        let solution = assert_optimal(
            Problem::minimize(power(&x, p)).subject_to([x.eq(2.0)]),
            2.0_f64.powf(p),
        );
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 2.0, epsilon = TOL);
    }

    for p in [0.0, 1.0, 2.0, 4.0, 6.0, 8.0] {
        let solution = assert_optimal(
            Problem::minimize(power(&x, p)).subject_to([x.eq(-2.0)]),
            (-2.0_f64).powf(p),
        );
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, -2.0, epsilon = TOL);
    }
    Ok(())
}

#[test]
fn power_constant_domains_match_variable_domains() {
    for p in [0.0, 1.0, 2.0, 4.0, 6.0] {
        assert_optimal(
            Problem::minimize(power(&constant(-2.0), p)),
            (-2.0_f64).powf(p),
        );
    }
    for p in [0.5, 1.5, 3.0, -1.0] {
        let expression = power(&constant(-2.0), p);
        let problem = if p > 0.0 && p < 1.0 {
            Problem::maximize(expression)
        } else {
            Problem::minimize(expression)
        };
        assert_infeasible(problem);
    }
    assert_infeasible(Problem::minimize(power(&constant(0.0), -1.0)));
}

#[test]
fn power_zero_boundary_and_negative_exponents() -> Result<()> {
    let x = variable(());
    for p in [0.5, 1.5, 3.0] {
        let exact_zero = power(&constant(0.0), p);
        let constant_problem = if p < 1.0 {
            Problem::maximize(exact_zero)
        } else {
            Problem::minimize(exact_zero)
        };
        assert_optimal(constant_problem, 0.0);

        let expression = power(&x, p);
        let problem = if p < 1.0 {
            Problem::maximize(expression)
        } else {
            Problem::minimize(expression)
        };
        let solution = problem.subject_to([x.eq(0.0)]).solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        // A solver iterate may cross zero within its feasibility tolerance.
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 0.0, epsilon = TOL);
    }
    for p in [-0.5, -1.0, -2.0] {
        assert_optimal(
            Problem::minimize(power(&x, p)).subject_to([x.eq(2.0)]),
            2.0_f64.powf(p),
        );
        for forbidden in [-1.0, 0.0] {
            // A finite upper bound avoids weak infeasibility at x = 0.
            assert_infeasible(
                Problem::minimize(constant(0.0))
                    .subject_to([power(&x, p).le(10.0), x.eq(forbidden)]),
            );
        }
    }
    Ok(())
}

#[test]
fn power_vector_and_matrix_values_preserve_shape() {
    for shape in [Shape::vector(3), Shape::matrix(2, 3)] {
        let x = variable(shape.clone());
        for p in [0.0, 1.0, 1.5, 6.0] {
            let values: Vec<_> = (0..shape.size())
                .map(|i| {
                    let magnitude = 1.0 + i as f64 / 4.0;
                    if p != 1.5 && i % 2 == 0 {
                        -magnitude
                    } else {
                        magnitude
                    }
                })
                .collect();
            let fixed = if shape.is_vector() {
                constant(values.clone())
            } else {
                constant(DMatrix::from_vec(
                    shape.rows(),
                    shape.cols(),
                    values.clone(),
                ))
            };
            let expression = power(&x, p);
            assert_eq!(expression.shape(), shape);
            let solution = assert_optimal(
                Problem::minimize(sum(&expression)).subject_to([x.eq(fixed.clone())]),
                values.iter().map(|value| value.powf(p)).sum(),
            );
            let evaluated = expression.value(&solution).unwrap();
            for (i, value) in values.iter().enumerate() {
                assert_abs_diff_eq!(
                    evaluated[(i % shape.rows(), i / shape.rows())],
                    value.powf(p),
                    epsilon = TOL
                );
            }
        }
    }
}

#[test]
fn power_domains_cover_every_vector_and_matrix_entry() {
    for shape in [Shape::vector(3), Shape::matrix(2, 3)] {
        let x = variable(shape.clone());
        for negative_entry in 0..shape.size() {
            let mut values = vec![1.0; shape.size()];
            values[negative_entry] = -1.0;
            let fixed = if shape.is_vector() {
                constant(values)
            } else {
                constant(DMatrix::from_vec(shape.rows(), shape.cols(), values))
            };
            assert_infeasible(Problem::minimize(sum(&power(&x, 1.5))).subject_to([x.eq(fixed)]));
        }
    }
}

#[test]
fn power_constraints_enforce_affine_input_domain() {
    let x = variable(());
    let shifted = 2.0 * &x - constant(3.0);
    for p in [1.5, 3.0] {
        assert_infeasible(
            Problem::minimize(constant(0.0)).subject_to([power(&shifted, p).le(10.0), x.eq(1.0)]),
        );
    }
}

#[test]
fn power_composes_with_signed_convex_and_concave_inputs() {
    let x = variable(());
    for (expression, expected) in [
        (power(&abs(&x), 1.5), 2.0_f64.powf(1.5)),
        (power(&pos(&x), 3.0), 0.0),
        (power(&(-abs(&x)), 2.0), 4.0),
        (power(&(-abs(&x)), 4.0), 16.0),
        (power(&(-abs(&x)), 6.0), 64.0),
    ] {
        assert_optimal(
            Problem::minimize(expression).subject_to([x.eq(-2.0)]),
            expected,
        );
    }

    let x = variable(2);
    assert_optimal(
        Problem::minimize(power(&norm2(&x), 3.0)).subject_to([x.eq(constant(vec![-3.0, 4.0]))]),
        125.0,
    );
}

#[test]
fn power_composes_with_concave_nonnegative_domain_inputs() -> Result<()> {
    let x = variable(());
    let concave = constant(4.0) - power(&x, 2.0);
    let square_root = sqrt(&concave);
    let reciprocal = power(&concave, -1.0);

    let solution = assert_optimal(Problem::maximize(square_root.clone()), 2.0);
    assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 0.0, epsilon = TOL);
    let solution = assert_optimal(Problem::minimize(reciprocal.clone()), 0.25);
    assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 0.0, epsilon = TOL);

    assert_infeasible(Problem::maximize(square_root).subject_to([x.eq(3.0)]));
    assert_infeasible(Problem::minimize(reciprocal).subject_to([x.eq(3.0)]));
    Ok(())
}

#[test]
fn power_composes_with_logarithm() -> Result<()> {
    let x = variable(());
    let square_root = sqrt(&log(&x));
    let reciprocal = power(&log(&x), -1.0);
    let upper_bound = 2.0_f64.exp();

    let solution = assert_optimal(
        Problem::maximize(square_root.clone()).subject_to([x.le(upper_bound)]),
        2.0_f64.sqrt(),
    );
    assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, upper_bound, epsilon = TOL);
    let solution = assert_optimal(
        Problem::minimize(reciprocal.clone()).subject_to([x.le(upper_bound)]),
        0.5,
    );
    assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, upper_bound, epsilon = TOL);

    assert_infeasible(Problem::maximize(square_root).subject_to([x.eq(0.5)]));
    assert_infeasible(Problem::minimize(reciprocal).subject_to([x.eq(0.5)]));
    Ok(())
}

#[test]
fn power_rejects_unsafe_compositions_before_canonicalization() {
    let x = variable(());
    for expression in [
        power(&(power(&x, 2.0) - constant(1.0)), 1.5),
        power(&(power(&x, 2.0) - constant(1.0)), 3.0),
        power(&(power(&x, 2.0) - constant(1.0)), 2.0),
        power(&(-abs(&x)), 3.0),
        power(&log(&x), 2.0),
        sqrt(&abs(&x)),
        power(&abs(&x), -1.0),
        power(&(&x * &x), 0.0),
    ] {
        let problem = Problem::minimize(expression);
        assert!(!problem.is_dcp());
        assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
    }
}

#[test]
fn power_retains_hidden_child_domains() {
    let x = variable(());
    let restricted = power(&x, 1.5);
    for expression in [
        0.0 * &restricted,
        power(&restricted, 0.0),
        power(&restricted, 1.0),
    ] {
        assert_infeasible(Problem::minimize(expression).subject_to([x.eq(-1.0)]));
    }
    for invalid in [
        power(&constant(-1.0), 1.5),
        power(&constant(-1.0), 3.0),
        power(&constant(0.0), -1.0),
        log(&constant(-1.0)),
    ] {
        for expression in [0.0 * &invalid, power(&invalid, 0.0)] {
            assert_infeasible(Problem::minimize(expression));
        }
    }
}

#[test]
fn power_rejects_nonfinite_exponents() {
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for x in [variable(()), constant(2.0)] {
            let problem = Problem::minimize(power(&x, p));
            assert!(!problem.is_dcp());
            assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
        }
    }
}

#[test]
fn power_auxiliary_domains_preserve_explicit_constraint_duals() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let problem = Problem::minimize(power(&x, 3.0) + 3.0 * &y).subject_to([
        power(&y, 1.5).le(4.0),
        x.ge(1.0),
        y.eq(2.0),
    ]);
    let solution = assert_optimal(problem.clone(), 7.0);
    assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 1.0, epsilon = TOL);
    assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 2.0, epsilon = TOL);
    let constraints = problem.constraints();
    assert_abs_diff_eq!(
        constraints[0].dual_value(&solution)?.as_scalar()?,
        0.0,
        epsilon = TOL
    );
    assert_abs_diff_eq!(
        constraints[1].dual_value(&solution)?.as_scalar()?,
        3.0,
        epsilon = TOL
    );
    assert_abs_diff_eq!(
        constraints[2].dual_value(&solution)?.as_scalar()?,
        -3.0,
        epsilon = TOL
    );
    assert!(problem.compile()?.constraint_rows(3).is_none());
    Ok(())
}
