/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Sparse constants, matrix operations, and indexing.

use super::TOL;
use cvxrust::expr::IndexSpec;
use cvxrust::prelude::*;
use std::sync::Arc;

#[test]
fn reductions_reject_incompatible_products() {
    for x in [variable(3), ones(3)] {
        let product = matmul(&eye(2), &x);
        for problem in [
            Problem::minimize(sum(&product)),
            Problem::minimize(norm2(&product)),
            Problem::minimize(constant(0.0)).constraint(sum(&product).eq(1.0)),
        ] {
            assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
        }
    }
}

#[test]
fn single_operand_stacks_preserve_the_column_axis() -> Result<()> {
    for (x, values, expected) in [
        (variable(()), constant(3.0), 3.0),
        (variable(2), constant_vec(vec![3.0, 4.0]), 7.0),
    ] {
        for column in [hstack(vec![x.clone()]), vstack(vec![x.clone()])] {
            assert_eq!(column.shape(), Shape::matrix(x.shape().rows(), 1));
            let objective = sum(&sum_axis(&column, 1));
            let solution = Problem::minimize(objective.clone())
                .constraint(x.eq(values.clone()))
                .solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert!((solution.value.unwrap() - expected).abs() < TOL);
            assert!((objective.value(&solution)?.as_scalar()? - expected).abs() < TOL);
        }
    }
    Ok(())
}

#[test]
fn scalar_addition_preserves_singleton_matrix_axes() -> Result<()> {
    let x = variable(1);
    for column in [hstack(vec![x.clone()]), vstack(vec![x.clone()])] {
        for matrix in [constant(1.0) - &column, -&column + constant(1.0)] {
            assert_eq!(matrix.shape(), Shape::matrix(1, 1));
            for (objective, expected) in [
                (sum_axis(&transpose(&matrix), 1), 0.75),
                (sum(&cvxrust::atoms::slice(&matrix, 1, 1)), 0.0),
            ] {
                let solution = Problem::minimize(objective.clone())
                    .constraint(x.eq(0.25))
                    .solve()?;
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert!((solution.value.unwrap() - expected).abs() < TOL);
                assert!((objective.value(&solution)?.as_scalar()? - expected).abs() < TOL);
            }
        }
    }
    Ok(())
}

#[test]
fn incompatible_stack_operands_return_errors() -> Result<()> {
    let context = Problem::minimize(constant(0.0)).solve()?;
    assert_eq!(context.status, SolveStatus::Optimal);
    for expr in [
        Expr::HStack(vec![Arc::new(ones(2)), Arc::new(ones(3))]),
        Expr::VStack(vec![Arc::new(ones((1, 2))), Arc::new(ones((1, 3)))]),
    ] {
        assert!(matches!(
            expr.value(&context),
            Err(CvxError::InvalidProblem(_))
        ));
        assert!(matches!(
            Problem::minimize(sum(&expr)).solve(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
    Ok(())
}

#[test]
fn invalid_index_specs_fail_before_canonicalization() -> Result<()> {
    let context = Problem::minimize(constant(0.0)).solve()?;
    assert_eq!(context.status, SolveStatus::Optimal);
    let matrix = Arc::new(ones((2, 3)));
    for spec in [
        IndexSpec::element(vec![0]),
        IndexSpec::range(0, 1),
        IndexSpec::element(vec![0, 3]),
        IndexSpec {
            ranges: vec![Some((1, 0, 1)), None],
            drop_axes: vec![false, false],
        },
        IndexSpec {
            ranges: vec![None, Some((0, 1, 0))],
            drop_axes: vec![false, false],
        },
        IndexSpec {
            ranges: vec![Some((0, 0, 1)), None],
            drop_axes: vec![true, false],
        },
        IndexSpec {
            ranges: vec![None, Some((0, 2, 1))],
            drop_axes: vec![false, true],
        },
    ] {
        let row = Expr::Index(matrix.clone(), spec.clone());
        assert!(matches!(
            row.value(&context),
            Err(CvxError::InvalidProblem(_))
        ));
        let nested = Expr::Index(Arc::new(row.clone()), IndexSpec::all());
        let indexed_var = Expr::Index(Arc::new(variable((2, 3))), spec);
        for problem in [
            Problem::minimize(sum(&diag(&row))),
            Problem::minimize(sum(&nested)),
            Problem::minimize(constant(0.0)).constraint(sum(&indexed_var).eq(0.0)),
        ] {
            assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
        }
    }
    Ok(())
}

#[test]
fn index_validation_rejects_malformed_sources() {
    let x = variable(3);
    let bad_range = IndexSpec {
        ranges: vec![Some((0, 3, 0))],
        drop_axes: vec![false],
    };
    for source in [
        matmul(&eye(2), &x),
        Expr::Sum(Arc::new(x.clone()), Some(1)),
        Expr::Index(Arc::new(x), bad_range),
    ] {
        let quadratic = Problem::minimize(quad_form(&source, &eye(2))).build();
        assert!(!quadratic.is_dcp());
        let indexed = Expr::Index(Arc::new(source), IndexSpec::all());
        for objective in [sum(&indexed), indexed] {
            assert!(matches!(
                Problem::minimize(objective).solve(),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }
}

#[test]
fn index_specs_preserve_all_entries_and_column_selections() -> Result<()> {
    let x = variable(3);
    let column = constant_vec(vec![1.0, 2.0, 3.0]);
    let solution = Problem::minimize(constant(0.0))
        .constraint(x.eq(column.clone()))
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    for (source, spec, expected) in [
        (ones((2, 3)), IndexSpec::all(), 6.0),
        (x.clone(), IndexSpec::element(vec![1]), 2.0),
        (column.clone(), IndexSpec::element(vec![1]), 2.0),
        (column.clone(), IndexSpec::range(1, 3), 5.0),
        (
            x.clone(),
            IndexSpec {
                ranges: vec![Some((0, 3, 2))],
                drop_axes: vec![false],
            },
            4.0,
        ),
    ] {
        let objective = sum(&Expr::Index(Arc::new(source), spec));
        assert!((objective.value(&solution)?.as_scalar()? - expected).abs() < TOL);
        let result = Problem::minimize(objective)
            .constraint(x.eq(column.clone()))
            .solve()?;
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.value.unwrap() - expected).abs() < TOL);
    }
    Ok(())
}

fn assert_cumsum_constraint_values(
    cumulative: &Expr,
    output: &Expr,
    solution: &Solution,
    expected: &[f64],
) {
    const CUMSUM_TOL: f64 = 1e-6;

    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_eq!(cumulative.shape(), output.shape());
    let evaluated = cumulative.value(solution).unwrap();
    let solved = output.value(solution).unwrap();
    let rows = output.shape().rows();
    for (index, &expected) in expected.iter().enumerate() {
        let position = (index % rows, index / rows);
        assert!(
            (solved[position] - expected).abs() < CUMSUM_TOL,
            "entry {position:?}: expected {expected}, got {}",
            solved[position]
        );
        assert!(
            (evaluated[position] - expected).abs() < CUMSUM_TOL,
            "evaluated entry {position:?}: expected {expected}, got {}",
            evaluated[position]
        );
    }
}

#[test]
fn cumsum_constraints_preserve_axes_and_shapes() {
    // Entries and expected results use column-major ordering.
    for (shape, entries, expected_columns, expected_rows) in [
        (Shape::scalar(), vec![2.0], vec![2.0], vec![2.0]),
        (
            Shape::vector(3),
            vec![1.0, 2.0, 3.0],
            vec![1.0, 3.0, 6.0],
            vec![1.0, 2.0, 3.0],
        ),
        (
            Shape::matrix(3, 1),
            vec![1.0, 2.0, 3.0],
            vec![1.0, 3.0, 6.0],
            vec![1.0, 2.0, 3.0],
        ),
        (
            Shape::matrix(1, 3),
            vec![1.0, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
            vec![1.0, 3.0, 6.0],
        ),
        (
            Shape::matrix(2, 2),
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1.0, 3.0, 3.0, 7.0],
            vec![1.0, 2.0, 4.0, 6.0],
        ),
        (
            Shape::matrix(2, 3),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1.0, 3.0, 3.0, 7.0, 5.0, 11.0],
            vec![1.0, 2.0, 4.0, 6.0, 9.0, 12.0],
        ),
        (
            Shape::matrix(3, 2),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![1.0, 3.0, 6.0, 4.0, 9.0, 15.0],
            vec![1.0, 2.0, 3.0, 5.0, 7.0, 9.0],
        ),
    ] {
        let values = constant_matrix(entries, shape.rows(), shape.cols());
        let x = variable(shape.clone());
        let y = variable(shape.clone());
        let mut cases = vec![
            (cumsum(&x), &expected_columns),
            (cumsum_axis(&x, 0), &expected_columns),
        ];
        if shape.is_matrix() {
            cases.push((cumsum_axis(&x, 1), &expected_rows));
        }
        for (cumulative, expected) in cases {
            let solution = Problem::minimize(sum(&y))
                .subject_to([x.eq(values.clone()), y.eq(cumulative.clone())])
                .solve()
                .unwrap();
            assert_cumsum_constraint_values(&cumulative, &y, &solution, expected);
            assert!((solution.value.unwrap() - expected.iter().sum::<f64>()).abs() < TOL);
        }
    }
}

#[test]
fn cumsum_constraints_preserve_affine_offsets_and_constants() {
    let x = variable((2, 3));
    let y = variable((2, 3));
    let values = constant_matrix(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let offsets = constant_matrix(vec![-1.0, 1.0, 2.0, -2.0, 3.0, -3.0], 2, 3);
    for (input, expected_columns, expected_rows) in [
        (
            &x * 2.0 + offsets,
            vec![1.0, 6.0, 8.0, 14.0, 13.0, 22.0],
            vec![1.0, 5.0, 9.0, 11.0, 22.0, 20.0],
        ),
        (
            values.clone(),
            vec![1.0, 3.0, 3.0, 7.0, 5.0, 11.0],
            vec![1.0, 2.0, 4.0, 6.0, 9.0, 12.0],
        ),
    ] {
        for (cumulative, expected) in [
            (cumsum(&input), &expected_columns),
            (cumsum_axis(&input, 0), &expected_columns),
            (cumsum_axis(&input, 1), &expected_rows),
        ] {
            let solution = Problem::minimize(sum(&y))
                .subject_to([x.eq(values.clone()), y.eq(cumulative.clone())])
                .solve()
                .unwrap();
            assert_cumsum_constraint_values(&cumulative, &y, &solution, expected);
        }
    }
}

#[test]
fn cumsum_matrix_objective_finds_columnwise_optimizer() -> Result<()> {
    let x = variable((2, 2));
    let objective = sum(&cumsum(&x)) - select(&x, AxisIndex::Index(1), AxisIndex::Index(0));
    let solution = Problem::minimize(objective.clone())
        .subject_to([x.ge(0.0), sum(&x).eq(1.0)])
        .solve()
        .unwrap();

    assert_eq!(solution.status, SolveStatus::Optimal);
    // The columnwise objective has coefficients [2, 0, 2, 1].
    // Flattened accumulation would instead select the last entry.
    let solved = &solution[&x];
    for (index, expected) in [0.0, 1.0, 0.0, 0.0].into_iter().enumerate() {
        assert!((solved[(index % 2, index / 2)] - expected).abs() < TOL);
    }
    assert!(solution.value.unwrap().abs() < TOL);
    assert!(objective.value(&solution)?.as_scalar()?.abs() < TOL);
    Ok(())
}

#[test]
fn diagonal_objectives_distinguish_vectors_and_matrices() -> Result<()> {
    for (shape, entries, expected, scalar_diagonal) in [
        (Shape::scalar(), vec![2.0], 2.0, true),
        (Shape::vector(2), vec![2.0, 3.0], 5.0, false),
        (Shape::matrix(2, 1), vec![2.0, 3.0], 2.0, true),
        (Shape::matrix(1, 2), vec![2.0, 3.0], 2.0, true),
        (Shape::matrix(2, 2), vec![2.0, 3.0, 4.0, 5.0], 7.0, false),
    ] {
        let values = constant_matrix(entries, shape.rows(), shape.cols());
        let x = variable(shape);
        let diagonal = diag(&x);
        let mut objectives = vec![sum(&diagonal)];
        if scalar_diagonal {
            objectives.push(diagonal);
        }
        for objective in objectives {
            for maximize in [false, true] {
                let builder = if maximize {
                    Problem::maximize(objective.clone())
                } else {
                    Problem::minimize(objective.clone())
                };
                let solution = builder.constraint(x.eq(values.clone())).solve().unwrap();
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert!((solution.value.unwrap() - expected).abs() < TOL);
                assert!((objective.value(&solution)?.as_scalar()? - expected).abs() < TOL);
            }
        }
    }
    Ok(())
}

#[test]
fn rectangular_trace_objectives() -> Result<()> {
    for (rows, cols, expected) in [(2, 1, 2.0), (1, 2, 2.0), (2, 3, 4.0), (3, 2, 4.0)] {
        let x = variable((rows, cols));
        let objective = trace(&x);
        for maximize in [false, true] {
            let builder = if maximize {
                Problem::maximize(objective.clone())
            } else {
                Problem::minimize(objective.clone())
            };
            let solution = builder.constraint(x.eq(2.0)).solve().unwrap();
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert!((solution.value.unwrap() - expected).abs() < TOL);
            assert!((objective.value(&solution)?.as_scalar()? - expected).abs() < TOL);
        }
    }
    Ok(())
}

/// Sparse constants retain their entries during canonicalization.
#[test]
fn test_bug_sparse_constant_becomes_zero() {
    use nalgebra_sparse::{CooMatrix, CscMatrix};

    // Sparse column vector [1, 2, 3].
    let mut coo = CooMatrix::new(3, 1);
    coo.push(0, 0, 1.0);
    coo.push(1, 0, 2.0);
    coo.push(2, 0, 3.0);
    let sparse_vec: CscMatrix<f64> = CscMatrix::from(&coo);

    let sparse_const = constant_sparse(sparse_vec);
    let x = variable(3);

    // minimize sum(x) s.t. x >= sparse_const
    // With sparse_const = [1, 2, 3], optimal x = [1, 2, 3], value = 6
    let prob = Problem::minimize(sum(&x))
        .subject_to([x.ge(sparse_const)])
        .build();

    assert!(prob.is_dcp(), "Problem should be DCP");

    let solution = prob.solve().expect("Should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);

    let value = solution.value.expect("Should have value");
    let expected = 6.0; // sum([1, 2, 3])
    let rel_err = (value - expected).abs() / (1.0 + expected.abs());

    assert!(
        rel_err < TOL,
        "BUG: Sparse constant became zeros! Expected {}, got {} (rel_err={})",
        expected,
        value,
        rel_err
    );
}

/// Right matrix multiplication preserves the matrix coefficients.
#[test]
fn test_bug_right_matmul_broken() {
    use nalgebra::DMatrix;

    // Create a 2 x 2 matrix A = [[2, 0], [0, 3]]
    let a_matrix = DMatrix::from_vec(2, 2, vec![2.0, 0.0, 0.0, 3.0]);
    let a = constant_dmatrix(a_matrix);

    // x is a 1 x 2 row vector
    let x = variable((1, 2));

    // y = x A should be [2*x[0], 3*x[1]] (row vector multiplied by matrix)
    // minimize sum(y) s.t. x >= 1
    // Optimal x = [1, 1], y = [2, 3], value = 5.
    let y = matmul(&x, &a);
    let prob = Problem::minimize(sum(&y))
        .subject_to([x.ge(constant(1.0))])
        .build();

    assert!(prob.is_dcp(), "Problem should be DCP");

    let solution = prob.solve().expect("Should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);

    let value = solution.value.expect("Should have value");
    let expected = 5.0; // 2 + 3
    let rel_err = (value - expected).abs() / (1.0 + expected.abs());

    assert!(
        rel_err < TOL,
        "BUG: Right matmul x @ A didn't multiply! Expected {}, got {} (rel_err={})",
        expected,
        value,
        rel_err
    );
}

/// Left multiplication by a sparse matrix preserves its coefficients.
#[test]
fn test_bug_left_matmul_sparse_broken() {
    use nalgebra_sparse::{CooMatrix, CscMatrix};

    // Create a 2 x 2 sparse matrix A = [[2, 0], [0, 3]]
    let mut coo = CooMatrix::new(2, 2);
    coo.push(0, 0, 2.0);
    coo.push(1, 1, 3.0);
    let a_sparse: CscMatrix<f64> = CscMatrix::from(&coo);
    let a = constant_sparse(a_sparse);

    // x is a 2 x 1 column vector
    let x = variable(2);

    // y = A x should be [2*x[0], 3*x[1]]
    // minimize sum(y) s.t. x >= 1
    // Optimal x = [1, 1], y = [2, 3], value = 5.
    let y = matmul(&a, &x);
    let prob = Problem::minimize(sum(&y))
        .subject_to([x.ge(constant(1.0))])
        .build();

    assert!(prob.is_dcp(), "Problem should be DCP");

    let solution = prob.solve().expect("Should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);

    let value = solution.value.expect("Should have value");
    let expected = 5.0; // 2 + 3
    let rel_err = (value - expected).abs() / (1.0 + expected.abs());

    assert!(
        rel_err < TOL,
        "BUG: Left matmul with sparse A @ x didn't multiply! Expected {}, got {} (rel_err={})",
        expected,
        value,
        rel_err
    );
}

/// Test hstack: horizontal concatenation
#[test]
fn test_hstack() {
    let x = variable(3);
    let y = variable(3);

    // hstack([x, y]) creates a 3 x 2 matrix
    // minimize sum(hstack) s.t. x >= 1, y >= 2
    let h = hstack(vec![x.clone(), y.clone()]);
    let prob = Problem::minimize(sum(&h))
        .subject_to([x.ge(constant(1.0)), y.ge(constant(2.0))])
        .build();

    assert!(prob.is_dcp(), "hstack problem should be DCP");
    let solution = prob.solve().expect("should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);

    let value = solution.value.expect("should have value");
    let expected = 3.0 * 1.0 + 3.0 * 2.0; // 9.0
    let rel_err = (value - expected).abs() / (1.0 + expected.abs());
    assert!(
        rel_err < TOL,
        "hstack expected {}, got {} (rel_err={})",
        expected,
        value,
        rel_err
    );
}

/// Test weighted sum (equivalent to dot product)
#[test]
fn test_weighted_sum() {
    use nalgebra::DMatrix;

    let x = variable(3);
    // c = [1, 2, 3] as a row vector for matmul: c x
    let c_mat = DMatrix::from_vec(1, 3, vec![1.0, 2.0, 3.0]);
    let c = constant_dmatrix(c_mat);

    // minimize c x s.t. x >= 1
    // c x = 1*x_1 + 2*x_2 + 3*x_3
    // optimal: x = [1, 1, 1], value = 6
    let prob = Problem::minimize(matmul(&c, &x))
        .subject_to([x.ge(constant(1.0))])
        .build();

    assert!(prob.is_dcp(), "weighted sum problem should be DCP");
    let solution = prob.solve().expect("should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);

    let value = solution.value.expect("should have value");
    let expected = 6.0;
    let rel_err = (value - expected).abs() / (1.0 + expected.abs());
    assert!(
        rel_err < TOL,
        "weighted sum expected {}, got {} (rel_err={})",
        expected,
        value,
        rel_err
    );
}

/// Test transpose in optimization
#[test]
fn test_transpose_in_constraint() {
    let x = variable((2, 3)); // 2 x 3 matrix
    let _xt = transpose(&x); // 3 x 2 matrix

    // minimize sum(x) s.t. x >= 1
    let prob = Problem::minimize(sum(&x))
        .subject_to([x.ge(constant(1.0))])
        .build();

    assert!(prob.is_dcp(), "transpose problem should be DCP");
    let solution = prob.solve().expect("should solve");
    assert_eq!(solution.status, SolveStatus::Optimal);

    let value = solution.value.expect("should have value");
    let expected = 6.0; // 2*3 = 6 elements, each = 1
    let rel_err = (value - expected).abs() / (1.0 + expected.abs());
    assert!(rel_err < TOL, "expected {}, got {}", expected, value);
}

#[test]
fn test_index_slice_in_constraint() {
    // Test that index/slice operations work correctly in optimization
    // minimize sum(x) s.t. x[0:3] >= 1, x[3:5] >= 2
    // optimal: x = [1, 1, 1, 2, 2], value = 7
    use cvxrust::atoms::slice;

    let x = variable(5);
    let x_first = slice(&x, 0, 3); // x[0:3]
    let x_last = slice(&x, 3, 5); // x[3:5]

    let prob = Problem::minimize(sum(&x))
        .subject_to([x_first.ge(1.0), x_last.ge(2.0)])
        .build();

    assert!(prob.is_dcp());

    let solution = prob.solve().unwrap();
    assert_eq!(solution.status, SolveStatus::Optimal);

    // Check optimal value
    let val = solution.value.unwrap();
    assert!((val - 7.0).abs() < TOL, "Expected 7.0, got {}", val);

    // Check solution values
    let x_vals = &solution[&x];
    for i in 0..3 {
        assert!(
            (x_vals[(i, 0)] - 1.0).abs() < TOL,
            "x[{}] should be ~1.0",
            i
        );
    }
    for i in 3..5 {
        assert!(
            (x_vals[(i, 0)] - 2.0).abs() < TOL,
            "x[{}] should be ~2.0",
            i
        );
    }
}

#[test]
fn empty_slice_sums_preserve_fixed_variables() -> Result<()> {
    use cvxrust::atoms::slice;

    let vector = variable(3);
    let matrix = variable((3, 2));
    for (x, empty) in [
        (&vector, slice(&vector, 1, 1)),
        (&vector, slice(&vector, 3, 3)),
        (&matrix, slice(&matrix, 1, 1)),
        (&matrix, slicec(&matrix, 1, 1)),
        (
            &matrix,
            select(&matrix, AxisIndex::Slice(1, 1), AxisIndex::Slice(1, 1)),
        ),
    ] {
        let solution = Problem::minimize(sum(&empty))
            .constraint(x.eq(1.0))
            .solve()
            .unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(solution.value.unwrap().abs() < TOL);
        assert_eq!(empty.value(&solution)?.size(), 0);
        assert!(sum(&empty).value(&solution)?.as_scalar()?.abs() < TOL);
        let values = &solution[x];
        assert_eq!(values.shape(), (x.shape().rows(), x.shape().cols()));
        assert!(values.iter().all(|value| (value - 1.0).abs() < TOL));
    }
    Ok(())
}

#[test]
fn empty_constraints_preserve_explicit_dual_indices() {
    use cvxrust::atoms::slice;

    let x = variable(3).nonneg();
    let empty = slice(&x, 1, 1);
    let solution = Problem::minimize(sum(&x))
        .subject_to([
            empty.eq(7.0),
            x.ge(1.0),
            empty.ge(4.0),
            x.le(2.0),
            empty.le(-5.0),
        ])
        .solve()
        .unwrap();
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert!((solution.value.unwrap() - 3.0).abs() < TOL);
    for index in [0, 2, 4, 5] {
        assert!(solution.constraint_dual(index).is_none());
    }
    assert!((solution.constraint_dual(1).unwrap() - 1.0).abs() < TOL);
    assert!(solution.constraint_dual(3).unwrap().abs() < TOL);
}

#[test]
fn empty_slices_retain_operand_sign_bounds() {
    use cvxrust::atoms::slice;

    for nonnegative in [true, false] {
        let raw = variable(3);
        let (signed, forbidden) = if nonnegative {
            (raw.clone().nonneg(), -1.0)
        } else {
            (raw.clone().nonpos(), 1.0)
        };
        let solution = Problem::minimize(sum(&slice(&signed, 1, 1)))
            .constraint(raw.eq(forbidden))
            .solve()
            .unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
    }
}

#[test]
fn empty_variables_preserve_shapes_on_recovery() {
    for shape in [
        Shape::vector(0),
        Shape::matrix(0, 2),
        Shape::matrix(3, 0),
        Shape::matrix(0, 0),
    ] {
        let raw = variable(shape.clone());
        for x in [raw.clone(), raw.clone().nonneg(), raw.nonpos()] {
            let solution = Problem::minimize(sum(&x)).solve().unwrap();
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert!(solution.value.unwrap().abs() < TOL);
            assert_eq!(solution.primal.as_ref().unwrap().len(), 1);
            let value = x.value(&solution).unwrap();
            assert_eq!(value.size(), 0);
            assert_eq!(value.shape().rows(), shape.rows());
            assert_eq!(value.shape().cols(), shape.cols());
            assert!(solution.constraint_dual(0).is_none());
        }
    }
}

#[test]
fn empty_slice_sums_solve_without_explicit_constraints() {
    use cvxrust::atoms::slice;

    for input in [variable(3), constant_vec(vec![1.0, 2.0, 3.0])] {
        let empty = slice(&input, 1, 1);
        let solution = Problem::minimize(sum(&empty)).solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(solution.value.unwrap().abs() < TOL);
        assert_eq!(empty.value(&solution).unwrap().size(), 0);
    }
}

#[test]
fn test_index_single_element() {
    // Test single element indexing
    // minimize x[0] s.t. x >= 0, sum(x) == 5
    // optimal: x = [0, 5, 0, ...], value = 0 (put all in other elements)
    use cvxrust::atoms::index;

    let x = variable(3);
    let x0 = index(&x, 0); // x[0]

    let prob = Problem::minimize(x0)
        .subject_to([x.ge(0.0), sum(&x).eq(5.0)])
        .build();

    assert!(prob.is_dcp());

    let solution = prob.solve().unwrap();
    assert_eq!(solution.status, SolveStatus::Optimal);

    // x[0] should be 0, other elements should sum to 5
    let x_vals = &solution[&x];
    assert!(x_vals[(0, 0)].abs() < TOL, "x[0] should be ~0");
    assert!((x_vals[(1, 0)] + x_vals[(2, 0)] - 5.0).abs() < TOL);
}

#[test]
fn test_transpose_in_matmul() {
    // Test that transpose works correctly with matmul
    // minimize ||A x - b||_2 where A is 3 x 2, x is 2 x 1, b is 3 x 1
    // This is equivalent to minimize ||A x - b||_2
    // Also test: A^T A x should work
    let x = VariableBuilder::new(Shape::vector(2)).build();

    // A = [[1, 2], [3, 4], [5, 6]] (3 x 2 matrix, column-major)
    let a = constant_matrix(vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0], 3, 2);
    // b = [1, 2, 3]
    let b = constant_vec(vec![1.0, 2.0, 3.0]);

    // Least squares: minimize ||A x - b||_2^2
    let residual = &matmul(&a, &x) - &b;
    let obj = sum_squares(&residual);

    let prob = Problem::minimize(obj).build();
    assert!(prob.is_dcp());

    let solution = prob.solve().unwrap();
    assert_eq!(solution.status, SolveStatus::Optimal);

    // Verify A^T A x gives correct shape
    let at = transpose(&a);
    let ata = matmul(&at, &a); // Should be 2 x 2
    let atax = matmul(&ata, &x); // Should be 2 x 1
    assert_eq!(atax.shape(), Shape::vector(2));
}
