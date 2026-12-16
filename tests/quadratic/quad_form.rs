/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use cvxrust::prelude::*;
use nalgebra::DMatrix;

const TOL: f64 = 1e-4;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL * (1.0 + expected.abs()),
        "expected {expected}, got {actual}"
    );
}

fn solve(problem: Problem, expected: f64) -> Solution {
    assert!(problem.is_dcp());
    let solution = problem.solve().expect("quadratic problem should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);
    let reported = solution.value.unwrap();
    let evaluated = problem
        .objective()
        .expr()
        .value(&solution)
        .unwrap()
        .as_scalar()
        .unwrap();
    assert_close(reported, expected);
    assert_close(reported, evaluated);
    solution
}

fn assert_vector(x: &Expr, solution: &Solution, expected: &[f64]) {
    let values = x.value(solution).unwrap();
    for (row, &value) in expected.iter().enumerate() {
        assert_close(values[(row, 0)], value);
    }
}

#[test]
fn quad_form_issue_14_objective_sum() {
    let x = variable(2);
    let p = constant(DMatrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 2.0]));
    let solution = solve(Problem::minimize(quad_form(&x, &p) - sum(&x)), -0.25);
    assert_vector(&x, &solution, &[0.25, 0.25]);
}

#[test]
fn quad_form_linear_maps_and_offsets() {
    // With x[0] = 1, (A x)^T P (A x) = 2 + 10*x[1] + 15*x[1]^2.
    let x = variable(2);
    let a = constant(DMatrix::from_vec(2, 2, vec![1.0, 0.0, 2.0, 1.0]));
    let p = constant(DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0]));
    let solution = solve(
        Problem::minimize(quad_form(&matmul(&a, &x), &p)).subject_to([select(
            &x,
            AxisIndex::Index(0),
            AxisIndex::All,
        )
        .eq(1.0)]),
        1.0 / 3.0,
    );
    assert_vector(&x, &solution, &[1.0, -1.0 / 3.0]);

    // The normal equations are [[6, 4], [4, 7]] x = [2, 6].
    let x = variable(2);
    let a = constant(DMatrix::from_vec(3, 2, vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0]));
    let p = constant(DMatrix::from_vec(
        3,
        3,
        vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0],
    ));
    let residual = matmul(&a, &x) - constant(vec![1.0, 2.0, 0.0]);
    let solution = solve(Problem::minimize(quad_form(&residual, &p)), 108.0 / 13.0);
    assert_vector(&x, &solution, &[-5.0 / 13.0, 14.0 / 13.0]);
}

#[test]
fn quad_form_cross_variable_terms() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let z = vstack(vec![&x + constant(1.0), &y - constant(1.0)]);
    let p = constant(DMatrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0]));
    // P * [2, 1] = [5, 5], so z = [2, 1] minimizes z^T P z - 10*sum(z).
    let solution = solve(Problem::minimize(quad_form(&z, &p) - 10.0 * sum(&z)), -15.0);
    assert_close(x.value(&solution)?.as_scalar()?, 1.0);
    assert_close(y.value(&solution)?.as_scalar()?, 2.0);
    Ok(())
}

#[test]
fn quad_form_with_norm1_regularization() {
    let x = variable(2);
    let p = constant(DMatrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 3.0]));
    let residual = &x - constant(vec![2.0, 3.0]);
    let solution = solve(
        Problem::minimize(quad_form(&residual, &p) + norm1(&x)),
        115.0 / 24.0,
    );
    assert_vector(&x, &solution, &[7.0 / 4.0, 17.0 / 6.0]);
}

#[test]
fn quad_form_scaling_sums_and_maximization() -> Result<()> {
    let x = variable(());
    let q2 = quad_form(&x, &constant(2.0));
    let q3 = quad_form(&x, &constant(DMatrix::from_vec(1, 1, vec![3.0])));
    let objective = &q2 * 2.0 + 3.0 * (&q3 / 3.0) - 14.0 * &x + constant(5.0);
    let solution = solve(Problem::minimize(objective.clone()), -2.0);
    assert_close(x.value(&solution)?.as_scalar()?, 1.0);
    let solution = solve(Problem::maximize(-objective), 2.0);
    assert_close(x.value(&solution)?.as_scalar()?, 1.0);

    let objective = quad_form(&x, &constant(-7.0)) + 14.0 * &x - constant(5.0);
    let solution = solve(Problem::maximize(objective), 2.0);
    assert_close(x.value(&solution)?.as_scalar()?, 1.0);
    Ok(())
}

#[test]
fn quad_form_constraints_preserve_sign_and_duals() -> Result<()> {
    for sign in [1.0, -1.0] {
        let x = VariableBuilder::new(2).nonneg().build();
        let residual = &x - constant(vec![1.0, 1.0]);
        let p = constant(DMatrix::from_vec(2, 2, vec![4.0 * sign, 0.0, 0.0, sign]));
        let q = quad_form(&residual, &p);
        let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
        let first = select(&x, AxisIndex::Index(0), AxisIndex::All);
        let second = select(&x, AxisIndex::Index(1), AxisIndex::All);
        let problem =
            Problem::maximize(first.clone()).subject_to([second.ge(0.5), bound, first.le(2.0)]);
        let solution = solve(problem.clone(), 1.5);
        assert_vector(&x, &solution, &[1.5, 1.0]);
        assert_close(q.value(&solution)?.as_scalar()?, sign);
        let constraints = problem.constraints();
        assert_close(constraints[0].dual_value(&solution)?.as_scalar()?, 0.0);
        assert_close(constraints[1].dual_value(&solution)?.as_scalar()?, 0.25);
        assert_close(constraints[2].dual_value(&solution)?.as_scalar()?, 0.0);
        assert!(problem.compile()?.constraint_rows(3).is_none());
    }
    Ok(())
}

#[test]
fn quad_form_nondiagonal_affine_constraints() -> Result<()> {
    for sign in [1.0, -1.0] {
        let x = variable(());
        let y = variable(());
        let z = vstack(vec![
            2.0 * &x + &y + constant(1.0),
            &x + 3.0 * &y - constant(2.0),
        ]);
        let p = constant(DMatrix::from_vec(
            2,
            2,
            vec![2.0 * sign, sign, sign, 2.0 * sign],
        ));
        let q = quad_form(&z, &p);
        let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
        // Ellipsoid center: (-1, 1); quadratic matrix: [[14, 17], [17, 26]].
        let radius = (26.0_f64 / 75.0).sqrt();
        let solution = solve(
            Problem::maximize(x.clone()).subject_to([bound]),
            -1.0 + radius,
        );
        assert_close(x.value(&solution)?.as_scalar()?, -1.0 + radius);
        assert_close(
            y.value(&solution)?.as_scalar()?,
            1.0 - 17.0 / (75.0 * radius),
        );
        assert_close(q.value(&solution)?.as_scalar()?, sign);
    }
    Ok(())
}

#[test]
fn quad_form_nested_nonlinear_objectives() -> Result<()> {
    let x = variable(());
    let q = quad_form(&x, &constant(DMatrix::from_vec(1, 1, vec![2.0])));
    let solution = solve(
        Problem::minimize(maximum([q.clone(), constant(1.0)])).subject_to([x.ge(1.0)]),
        2.0,
    );
    assert_close(x.value(&solution)?.as_scalar()?, 1.0);

    let q = quad_form(&x, &constant(DMatrix::from_vec(1, 1, vec![-2.0])));
    let solution = solve(
        Problem::maximize(log(&(q + constant(3.0)))).subject_to([x.ge(0.5)]),
        2.5_f64.ln(),
    );
    assert_close(x.value(&solution)?.as_scalar()?, 0.5);
    Ok(())
}

#[test]
fn quad_form_scalar_and_dense_one_by_one() -> Result<()> {
    for weight in [2.0, -2.0] {
        for p in [
            constant(weight),
            constant(DMatrix::from_vec(1, 1, vec![weight])),
        ] {
            let x = variable(());
            let q = quad_form(&x, &p);
            let objective = if weight > 0.0 {
                Problem::minimize(q.clone())
            } else {
                Problem::maximize(q.clone())
            };
            let solution = solve(objective.subject_to([x.ge(1.0)]), weight);
            assert_close(x.value(&solution)?.as_scalar()?, 1.0);

            let bound = if weight > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
            let radius = 1.0 / weight.abs().sqrt();
            let solution = solve(Problem::maximize(x.clone()).subject_to([bound]), radius);
            assert_close(x.value(&solution)?.as_scalar()?, radius);
            assert_close(q.value(&solution)?.as_scalar()?, weight.signum());
        }
    }

    let x = variable(());
    let q = quad_form(&x, &constant(0.0));
    let solution = solve(
        Problem::minimize(q.clone() + &x).subject_to([x.ge(2.0)]),
        2.0,
    );
    assert_close(x.value(&solution)?.as_scalar()?, 2.0);
    let solution = solve(
        Problem::minimize(maximum([q.clone(), constant(1.0)])).subject_to([x.eq(2.0)]),
        1.0,
    );
    assert_close(x.value(&solution)?.as_scalar()?, 2.0);
    Ok(())
}

#[test]
fn quad_form_preserves_declared_variable_domains() -> Result<()> {
    for (x, offset) in [
        (VariableBuilder::new(()).nonneg().build(), 1.0),
        (VariableBuilder::new(()).nonpos().build(), -1.0),
    ] {
        let q = quad_form(&(&x + constant(offset)), &constant(2.0));
        let solution = solve(Problem::minimize(q), 2.0);
        assert_close(x.value(&solution)?.as_scalar()?, 0.0);
    }
    Ok(())
}

#[test]
fn quad_form_accepts_column_matrices() {
    let x = variable((2, 1));
    let values = constant(vec![3.0, 4.0]);
    let p = eye(2);
    solve(
        Problem::minimize(quad_form(&x, &p)).subject_to([x.eq(values.clone())]),
        25.0,
    );
    solve(Problem::minimize(quad_form(&values, &p)), 25.0);
}

#[test]
fn quad_form_rejects_incompatible_products_without_panicking() {
    let x = matmul(&eye(2), &variable(3));
    for problem in [
        Problem::maximize(quad_form(&x, &eye(2))),
        Problem::minimize(quad_form(&x, &constant(-1.0))),
    ] {
        assert!(!problem.is_dcp());
        assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
    }
}

#[test]
fn quad_form_rejects_mismatched_dimensions() {
    let p = eye(2);
    for shape in [(2, 0), (1, 2), (2, 2), (3, 1)] {
        for x in [variable(shape), ones(shape)] {
            let q = quad_form(&x, &p);
            for problem in [
                Problem::minimize(q.clone()),
                Problem::minimize(constant(0.0)).subject_to([q.le(1.0)]),
            ] {
                assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
                assert!(!problem.is_dcp());
            }
        }
    }
}

#[test]
fn quad_form_rejects_invalid_matrices() {
    for p in [
        variable((2, 2)),
        ones((2, 3)),
        constant(DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, -1.0])),
        constant(DMatrix::from_vec(2, 2, vec![1.0, 0.0, 2.0, 1.0])),
    ] {
        let x = variable(2);
        let q = quad_form(&x, &p);
        for problem in [Problem::minimize(q.clone()), Problem::maximize(q)] {
            assert!(!problem.is_dcp());
            assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
        }
    }
}
