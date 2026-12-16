/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use approx::assert_relative_eq;
use cvxrust::prelude::*;
use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

const TOL: f64 = 1e-4;

// helpers

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < TOL
}

// variable access

#[test]
fn test_value_scalar_variable() -> Result<()> {
    let x = variable(());
    let sol = Problem::minimize(x.clone())
        .subject_to([x.ge(2.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let value = x.value(&sol)?;
    assert!(matches!(value, Array::Scalar(_)));
    assert!(approx(value.as_scalar()?, 2.0));
    Ok(())
}

#[test]
fn test_value_vector_variable_indexing() -> Result<()> {
    let x = variable(3);
    let sol = Problem::minimize(sum(&x)).subject_to([x.ge(1.0)]).solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let vals = x.value(&sol)?;
    assert!(matches!(
        vals.as_scalar(),
        Err(CvxError::ShapeMismatch { .. })
    ));
    // Expression evaluation agrees with direct primal lookup.
    let stored = sol.primal(x.id()).unwrap();
    assert!(approx(vals[(0, 0)], stored[(0, 0)]));
    assert!(approx(vals[(1, 0)], stored[(1, 0)]));
    assert!(approx(vals[(2, 0)], stored[(2, 0)]));
    // All elements should be approximately 1.0
    for i in 0..3 {
        assert!(approx(vals[(i, 0)], 1.0));
    }
    Ok(())
}

#[test]
fn test_singleton_slices_preserve_dense_values_after_solving() -> Result<()> {
    for x in [variable(3), variable((3, 2))] {
        let (selected, expected_shape) = if x.shape().is_vector() {
            (slice(&x, 1, 2), Shape::vector(1))
        } else {
            (
                select(&x, AxisIndex::Slice(1, 2), AxisIndex::Slice(0, 1)),
                Shape::matrix(1, 1),
            )
        };
        assert_eq!(selected.shape(), expected_shape);
        for (problem, expected_objective) in [
            (Problem::minimize(sum(&x)), 2.0 * x.shape().size() as f64),
            (Problem::minimize(selected.clone()), 2.0),
            (Problem::maximize(selected.clone()), 2.0),
        ] {
            let solution = problem.subject_to([x.eq(2.0)]).solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert!(approx(solution.value.unwrap(), expected_objective));
            let selected_value = selected.value(&solution)?;
            assert!(approx(selected_value.as_scalar()?, 2.0));
            let Array::Dense(values) = selected_value else {
                panic!("a slice must retain dense storage");
            };
            assert_eq!(values.shape(), (1, 1));
            assert!(approx(values[(0, 0)], 2.0));
        }
    }
    Ok(())
}

// affine expressions

#[test]
fn test_dot_returns_a_scalar_for_vectors() -> Result<()> {
    let c = constant(vec![2.0, -3.0]);
    let x = variable(2);
    for product in [dot(&c, &x), dot(&x, &c)] {
        assert_eq!(product.shape(), Shape::scalar());
        let compiled = Problem::minimize(product.clone())
            .subject_to([x.eq(vec![4.0, 5.0])])
            .compile()?;
        assert_relative_eq!(compiled.q(), &[2.0, -3.0][..], epsilon = TOL);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(approx(solution.value.unwrap(), -7.0));
        let value = product.value(&solution)?;
        assert!(matches!(value, Array::Scalar(_)));
        assert!(approx(value.as_scalar()?, -7.0));
    }

    let column = reshape(&c, (2, 1));
    assert_eq!(dot(&column, &x).shape(), Shape::vector(1));
    assert_eq!(dot(&x, &column).shape(), Shape::matrix(1, 1));
    assert_eq!(dot(&column, &column).shape(), Shape::matrix(1, 1));
    Ok(())
}

#[test]
fn test_value_affine_scale_and_shift() -> Result<()> {
    // minimize x  s.t.  x >= 3  => x^* = 3
    // expr = 2*x + 1  =>  value = 7
    let x = variable(());
    let expr = &x * 2.0 + constant(1.0);
    let sol = Problem::minimize(x.clone())
        .subject_to([x.ge(3.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let v = expr.value(&sol)?.as_scalar()?;
    assert!(approx(v, 7.0), "expected 7.0, got {v}");
    Ok(())
}

#[test]
fn test_value_promote_public_atom() -> Result<()> {
    let x = variable(());
    let promoted = promote(&x, (2, 2));
    let sol = Problem::minimize(x.clone())
        .subject_to([x.eq(3.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let vals = promoted.value(&sol)?;
    assert!(approx(vals[(0, 0)], 3.0));
    assert!(approx(vals[(1, 0)], 3.0));
    assert!(approx(vals[(0, 1)], 3.0));
    assert!(approx(vals[(1, 1)], 3.0));
    Ok(())
}

#[test]
fn test_value_broadcasted_row_and_column_affine_expressions() -> Result<()> {
    let matrix = constant(DMatrix::from_vec(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
    let row = constant(DMatrix::from_vec(1, 3, vec![10.0, 20.0, 30.0]));
    let col = constant(DMatrix::from_vec(2, 1, vec![100.0, 200.0]));
    let x = variable(());
    let sol = Problem::minimize(x.clone())
        .subject_to([x.eq(0.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let row_sum = (&matrix + &row).value(&sol)?;
    assert!(approx(row_sum[(0, 0)], 11.0));
    assert!(approx(row_sum[(1, 0)], 14.0));
    assert!(approx(row_sum[(0, 2)], 33.0));
    assert!(approx(row_sum[(1, 2)], 36.0));

    let col_weighted = (&col * &matrix).value(&sol)?;
    assert!(approx(col_weighted[(0, 0)], 100.0));
    assert!(approx(col_weighted[(1, 0)], 800.0));
    assert!(approx(col_weighted[(0, 2)], 300.0));
    assert!(approx(col_weighted[(1, 2)], 1200.0));
    Ok(())
}

#[test]
fn test_value_matmul_residual() -> Result<()> {
    // minimize ||A x - b||^2  s.t.  x >= 0
    // A = I (2 x 2), b = [3, 4]  =>  x^* = [3, 4], residual = [0, 0]
    let a = constant(DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]));
    let b = constant(vec![3.0, 4.0]);
    let x = variable(2);
    let residual = matmul(&a, &x) - &b;

    let sol = Problem::minimize(sum_squares(&residual))
        .subject_to([x.ge(0.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let r = residual.value(&sol)?;
    assert!(approx(r[(0, 0)], 0.0));
    assert!(approx(r[(1, 0)], 0.0));
    Ok(())
}

#[test]
fn test_value_sum_of_vector() -> Result<()> {
    // minimize sum(x)  s.t.  x >= 2  =>  x^* = [2,2,2], sum = 6
    let x = variable(3);
    let sol = Problem::minimize(sum(&x)).subject_to([x.ge(2.0)]).solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let s = sum(&x).value(&sol)?.as_scalar()?;
    assert!(approx(s, 6.0), "expected 6.0, got {s}");
    Ok(())
}

#[test]
fn test_value_minimum_norm_on_simplex() -> Result<()> {
    let x = variable(5);
    let sol = Problem::minimize(norm2(&x))
        .subject_to([sum(&x).eq(1.0), x.ge(0.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let point = x.value(&sol)?;
    for i in 0..5 {
        assert!(approx(point[(i, 0)], 0.2));
    }
    assert!(approx(sum(&x).value(&sol)?.as_scalar()?, 1.0));
    Ok(())
}

// nonlinear atoms

#[test]
fn test_value_quad_form_requires_a_single_column() -> Result<()> {
    let sol = Problem::minimize(constant(0.0)).solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let p = eye(2);
    for columns in [0, 2] {
        let x = DMatrix::from_element(2, columns, 1.0);
        for input in [constant(CscMatrix::from(&x)), constant(x)] {
            assert!(matches!(
                quad_form(&input, &p).value(&sol),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }
    let x = constant(vec![3.0, 4.0]);
    assert!(approx(quad_form(&x, &p).value(&sol)?.as_scalar()?, 25.0));
    Ok(())
}

#[test]
fn test_value_norm2_matches_objective() -> Result<()> {
    // minimize norm2(x)  s.t.  x >= 1  =>  x^* = [1,1], norm2 = sqrt(2)
    let x = variable(2);
    let obj = norm2(&x);
    let sol = Problem::minimize(obj.clone())
        .subject_to([x.ge(1.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let reported = sol.value.unwrap();
    let via_eval = obj.value(&sol)?.as_scalar()?;
    assert!(
        approx(reported, via_eval),
        "reported={reported}, eval={via_eval}"
    );
    assert!(approx(reported, 2f64.sqrt()));
    Ok(())
}

#[test]
fn test_value_norm2_dense_and_sparse_magnitudes() -> Result<()> {
    let sol = Problem::minimize(constant(0.0)).solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    for (entries, expected) in [
        (vec![], 0.0),
        (vec![0.0, 0.0], 0.0),
        (vec![3.0, 4.0], 5.0),
        (vec![-3e200, 4e200], 5e200),
        (vec![3e-200, -4e-200], 5e-200),
        (vec![1e-200, 1e200], 1e200),
        (vec![1.0, f64::NEG_INFINITY], f64::INFINITY),
        (vec![f64::NAN, 1.0], f64::NAN),
        (vec![f64::INFINITY, f64::NAN], f64::NAN),
    ] {
        let x = DMatrix::from_vec(entries.len(), 1, entries);
        for input in [constant(CscMatrix::from(&x)), constant(x)] {
            let norm = norm2(&input).value(&sol)?.as_scalar()?;
            if expected.is_nan() {
                assert!(norm.is_nan());
            } else {
                assert_relative_eq!(norm, expected, epsilon = 0.0, max_relative = 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn test_value_norm1() -> Result<()> {
    // minimize norm1(x)  s.t.  x >= 1  =>  x^* = [1,1,1], norm1 = 3
    let x = variable(3);
    let obj = norm1(&x);
    let sol = Problem::minimize(obj.clone())
        .subject_to([x.ge(1.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let v = obj.value(&sol)?.as_scalar()?;
    assert!(approx(v, 3.0), "expected 3.0, got {v}");
    Ok(())
}

#[test]
fn test_value_norm_inf() -> Result<()> {
    // minimize norm_inf(x)  s.t.  x >= [1, 2]  =>  x^* = [1, 2], norm_inf = 2
    let x = variable(2);
    let obj = norm_inf(&x);
    let sol = Problem::minimize(obj.clone())
        .subject_to([x.ge(constant(vec![1.0, 2.0]))])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let v = obj.value(&sol)?.as_scalar()?;
    assert!(approx(v, 2.0), "expected 2.0, got {v}");
    Ok(())
}

#[test]
fn test_value_sum_squares_matches_objective() -> Result<()> {
    // minimize sum_squares(x)  s.t.  x >= 2  =>  x^* = [2,2], sum_squares = 8
    let x = variable(2);
    let obj = sum_squares(&x);
    let sol = Problem::minimize(obj.clone())
        .subject_to([x.ge(2.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let reported = sol.value.unwrap();
    let via_eval = obj.value(&sol)?.as_scalar()?;
    assert!(
        approx(reported, via_eval),
        "reported={reported}, eval={via_eval}"
    );
    assert!(approx(reported, 8.0));
    Ok(())
}

#[test]
fn test_value_abs() -> Result<()> {
    // minimize x  s.t.  x >= -5  =>  x^* = -5, abs(x) = 5
    let x = variable(());
    let sol = Problem::minimize(x.clone())
        .subject_to([x.ge(-5.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let v = abs(&x).value(&sol)?.as_scalar()?;
    assert!(approx(v, 5.0), "expected 5.0, got {v}");
    Ok(())
}

// Evaluation contexts

#[test]
fn test_value_propagates_missing_variable() -> Result<()> {
    let x = variable(());
    let y = variable(());
    let sol = Problem::minimize(x.clone())
        .subject_to([x.ge(1.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert!(approx(x.value(&sol)?.as_scalar()?, 1.0));

    for expr in [&x + &y, y] {
        assert!(matches!(expr.value(&sol), Err(CvxError::InvalidProblem(_))));
    }
    Ok(())
}

#[test]
fn test_value_uses_the_supplied_solution() -> Result<()> {
    let x = variable(2);
    let length = norm2(&x);
    let first = Problem::minimize(sum(&x))
        .subject_to([x.eq(constant(vec![3.0, 4.0]))])
        .solve()?;
    assert_eq!(first.status, SolveStatus::Optimal);
    let second = Problem::minimize(sum(&x))
        .subject_to([x.eq(constant(vec![5.0, 12.0]))])
        .solve()?;
    assert_eq!(second.status, SolveStatus::Optimal);

    assert!(approx(x.value(&first)?[(0, 0)], 3.0));
    assert!(approx(x.value(&second)?[(0, 0)], 5.0));
    assert!(approx(length.value(&first)?.as_scalar()?, 5.0));
    assert!(approx(length.value(&second)?.as_scalar()?, 13.0));
    Ok(())
}

#[test]
fn test_value_constant_without_variable_assignments() -> Result<()> {
    let sol = Problem::minimize(constant(1.0)).solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);
    let c = constant(42.0);
    assert!(approx(c.value(&sol)?.as_scalar()?, 42.0));
    Ok(())
}

// multiple variables

#[test]
fn test_value_expression_with_two_variables() -> Result<()> {
    // minimize x + y  s.t.  x >= 1, y >= 2  =>  x^* = 1, y^* = 2
    // evaluate x - y  =>  1 - 2 = -1
    let x = variable(());
    let y = variable(());
    let obj = x.clone() + y.clone();
    let diff = x.clone() - y.clone();

    let sol = Problem::minimize(obj)
        .subject_to([x.ge(1.0), y.ge(2.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let v = diff.value(&sol)?.as_scalar()?;
    assert!(approx(v, -1.0), "expected -1.0, got {v}");
    Ok(())
}

// Compare evaluated and stored values

#[test]
fn test_parity_scalar_variable() -> Result<()> {
    let x = variable(());
    let sol = Problem::minimize(x.clone())
        .subject_to([x.ge(5.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let stored = sol.primal(x.id()).unwrap();
    let evaluated = x.value(&sol)?.as_scalar()?;
    assert!(approx(evaluated, stored.as_scalar()?));
    assert!(approx(evaluated, 5.0));
    Ok(())
}

#[test]
fn test_parity_vector_variable_all_elements() -> Result<()> {
    let x = variable(4);
    let sol = Problem::minimize(sum(&x))
        .subject_to([x.ge(constant(vec![1.0, 2.0, 3.0, 4.0]))])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let stored = sol.primal(x.id()).unwrap();
    let evaluated = x.value(&sol)?;
    for i in 0..4 {
        assert!(
            approx(stored[(i, 0)], evaluated[(i, 0)]),
            "mismatch at row {i}"
        );
        assert!(approx(evaluated[(i, 0)], (i + 1) as f64));
    }
    Ok(())
}

#[test]
fn test_parity_large_vector_variable() -> Result<()> {
    let x = variable(5);
    let sol = Problem::minimize(sum(&x))
        .subject_to([x.ge(constant(vec![1.0, 2.0, 3.0, 4.0, 5.0]))])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let stored = sol.primal(x.id()).unwrap();
    let evaluated = x.value(&sol)?;
    for i in 0..5 {
        assert!(
            approx(stored[(i, 0)], evaluated[(i, 0)]),
            "mismatch at row {i}"
        );
        assert!(
            approx(evaluated[(i, 0)], (i + 1) as f64),
            "wrong value at row {i}"
        );
    }
    Ok(())
}

// Reported and evaluated objectives

#[test]
fn test_value_maximization_objective_matches_solution_value() -> Result<()> {
    let x = variable(2);
    let obj = constant(7.0) - norm2(&x);
    let sol = Problem::maximize(obj.clone())
        .subject_to([x.ge(1.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let via_sol = sol.value.unwrap();
    let via_expr = obj.value(&sol)?.as_scalar()?;
    assert!(approx(via_sol, 7.0 - 2f64.sqrt()));
    assert!(
        approx(via_sol, via_expr),
        "reported={via_sol}, evaluated={via_expr}"
    );
    Ok(())
}

#[test]
fn test_value_lp_objective_matches_solution_value() -> Result<()> {
    let x = variable(3);
    let c = constant(vec![1.0, 2.0, 3.0]);
    let obj = dot(&c, &x);
    let sol = Problem::minimize(obj.clone())
        .subject_to([x.ge(1.0)])
        .solve()?;
    assert_eq!(sol.status, SolveStatus::Optimal);

    let via_sol = sol.value.unwrap();
    let via_expr = obj.value(&sol)?.as_scalar()?;
    assert!(
        approx(via_sol, via_expr),
        "reported={via_sol}, evaluated={via_expr}"
    );
    assert!(approx(via_sol, 6.0)); // 1*1 + 2*1 + 3*1
    Ok(())
}
