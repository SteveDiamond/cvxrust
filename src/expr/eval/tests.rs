/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::*;
use crate::prelude::*;
use nalgebra::DMatrix;
use std::collections::HashMap;

/// Simple test context using a HashMap of variable values.
struct TestCtx(HashMap<ExprId, Array>);

impl Evaluable for TestCtx {
    fn primal(&self, id: ExprId) -> Option<&Array> {
        self.0.get(&id)
    }
}

fn make_var_scalar(val: f64) -> (Expr, TestCtx) {
    let x = variable(());
    let id = x.id();
    let mut map = HashMap::new();
    map.insert(id, Array::Scalar(val));
    (x, TestCtx(map))
}

fn make_var_vec(vals: Vec<f64>) -> (Expr, TestCtx) {
    let n = vals.len();
    let x = variable(n);
    let id = x.id();
    let mut map = HashMap::new();
    map.insert(id, Array::from(vals));
    (x, TestCtx(map))
}

fn direct_elementwise(a: &Expr, b: &Expr) -> [Expr; 4] {
    let a = a.clone();
    let b = b.clone();
    [
        Expr::new(ExprKind::Add(a.clone(), b.clone())),
        Expr::new(ExprKind::Mul(a.clone(), b.clone())),
        Expr::new(ExprKind::Maximum(vec![a.clone(), b.clone()])),
        Expr::new(ExprKind::Minimum(vec![a, b])),
    ]
}

fn assert_direct_elementwise_values(
    a: &Expr,
    b: &Expr,
    expanded_a: &DMatrix<f64>,
    expanded_b: &DMatrix<f64>,
    ctx: &TestCtx,
) {
    let expected = [
        expanded_a + expanded_b,
        expanded_a.component_mul(expanded_b),
        expanded_a.zip_map(expanded_b, f64::max),
        expanded_a.zip_map(expanded_b, f64::min),
    ];
    for (expression, expected) in direct_elementwise(a, b).into_iter().zip(expected) {
        let actual = affine::arr_to_dense(expression.value(ctx).unwrap());
        assert_eq!(actual.shape(), expected.shape());
        assert!((actual - expected).norm() < 1e-12);
    }
}

#[test]
fn test_eval_direct_elementwise_scalar_like_broadcasts() {
    let (x, ctx) = make_var_vec(vec![1.0, 3.0]);
    let expected_x = DMatrix::from_vec(2, 1, vec![1.0, 3.0]);
    for value in [0.0, 2.0] {
        let matrix = DMatrix::from_element(1, 1, value);
        let expanded = DMatrix::from_element(2, 1, value);
        for scalar in [
            constant(value),
            reshape(&constant(value), 1),
            constant(matrix.clone()),
            constant(crate::sparse::dense_to_csc(&matrix)),
        ] {
            assert_direct_elementwise_values(&x, &scalar, &expected_x, &expanded, &ctx);
            assert_direct_elementwise_values(&scalar, &x, &expanded, &expected_x, &ctx);
        }
    }
}

#[test]
fn test_eval_direct_elementwise_matrix_broadcasts() {
    let ctx = TestCtx(HashMap::new());
    let row = constant(nalgebra::DMatrix::from_vec(1, 3, vec![1.0, 3.0, 5.0]));
    let col = constant(nalgebra::DMatrix::from_vec(2, 1, vec![2.0, 4.0]));
    let matrix = constant(nalgebra::DMatrix::from_vec(
        2,
        3,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ));
    let row_expanded = DMatrix::from_vec(2, 3, vec![1.0, 1.0, 3.0, 3.0, 5.0, 5.0]);
    let col_expanded = DMatrix::from_vec(2, 3, vec![2.0, 4.0, 2.0, 4.0, 2.0, 4.0]);
    let matrix_values = DMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    for (a, b, expanded_a, expanded_b) in [
        (&row, &col, &row_expanded, &col_expanded),
        (&row, &matrix, &row_expanded, &matrix_values),
        (&col, &matrix, &col_expanded, &matrix_values),
    ] {
        assert_direct_elementwise_values(a, b, expanded_a, expanded_b, &ctx);
        assert_direct_elementwise_values(b, a, expanded_b, expanded_a, &ctx);
    }
}

#[test]
fn test_eval_direct_extrema_broadcast_multiple_and_nested_arguments() {
    let ctx = TestCtx(HashMap::new());
    let scalar = constant(3.0);
    let row = constant(nalgebra::DMatrix::from_vec(1, 3, vec![1.0, 3.0, 5.0]));
    let col = constant(nalgebra::DMatrix::from_vec(2, 1, vec![2.0, 4.0]));
    let args = vec![scalar.clone(), row.clone(), col.clone()];
    for (direct, nested, expected) in [
        (
            Expr::new(ExprKind::Maximum(args.clone())),
            Expr::new(ExprKind::Maximum(vec![
                Expr::new(ExprKind::Maximum(vec![scalar.clone(), row.clone()])),
                col.clone(),
            ])),
            vec![3.0, 4.0, 3.0, 4.0, 5.0, 5.0],
        ),
        (
            Expr::new(ExprKind::Minimum(args)),
            Expr::new(ExprKind::Minimum(vec![
                Expr::new(ExprKind::Minimum(vec![scalar, row])),
                col,
            ])),
            vec![1.0, 1.0, 2.0, 3.0, 2.0, 3.0],
        ),
    ] {
        let expected = DMatrix::from_vec(2, 3, expected);
        for expression in [direct, nested] {
            let actual = affine::arr_to_dense(expression.value(&ctx).unwrap());
            assert_eq!(actual.shape(), expected.shape());
            assert!((actual - &expected).norm() < 1e-12);
        }
    }
}

#[test]
fn test_eval_direct_elementwise_preserves_vector_shape_rules() {
    let (vector, ctx) = make_var_vec(vec![1.0, 3.0]);
    let column = constant(nalgebra::DMatrix::from_vec(2, 1, vec![2.0, 4.0]));
    let vector_values = DMatrix::from_vec(2, 1, vec![1.0, 3.0]);
    let column_values = DMatrix::from_vec(2, 1, vec![2.0, 4.0]);
    assert_direct_elementwise_values(&vector, &column, &vector_values, &column_values, &ctx);

    for other in [
        constant(nalgebra::DMatrix::from_vec(1, 2, vec![2.0, 4.0])),
        constant(nalgebra::DMatrix::from_vec(2, 3, vec![2.0; 6])),
        constant(vec![1.0, 2.0, 3.0]),
    ] {
        for expression in direct_elementwise(&vector, &other) {
            assert!(matches!(
                expression.value(&ctx),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }
}

#[test]
fn test_eval_direct_elementwise_rejects_mismatched_context_shape() {
    let x = variable(2);
    let ctx = TestCtx(HashMap::from([(x.id(), Array::from(vec![1.0, 2.0, 3.0]))]));
    for expression in direct_elementwise(&x, &constant(2.0)) {
        assert!(matches!(
            expression.value(&ctx),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_eval_rejects_mismatched_variable_values() {
    let x = variable(2);
    for binding in [Array::Scalar(1.0), Array::Dense(DMatrix::zeros(1, 2))] {
        let ctx = TestCtx(HashMap::from([(x.id(), binding)]));
        for expr in [&x, &norm2(&x)] {
            assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn test_eval_rejects_variables_with_more_than_two_axes() {
    for k in [0, 1, 2] {
        let x = variable(vec![1, 1, k]);
        let ctx = TestCtx(HashMap::from([(x.id(), Array::Scalar(3.0))]));
        for expr in [&x, &sum(&x)] {
            assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        }
    }
}

#[test]
fn test_eval_rejects_targets_with_more_than_two_axes() {
    let (x, ctx) = make_var_scalar(3.0);
    for k in [0, 1, 2] {
        let shape = vec![1, 1, k];
        for expr in [
            promote(&x, shape.clone()),
            promote(&constant(3.0), shape.clone()),
            reshape(&ones(k), shape.clone()),
            ones(shape.clone()),
            zeros(shape.clone()),
        ] {
            assert_eq!(expr.shape().dims(), shape);
            for value in [expr.value(&ctx), sum(&expr).value(&ctx)] {
                assert!(matches!(value, Err(CvxError::InvalidProblem(_))));
            }
        }
    }
}

#[test]
fn test_eval_variable() {
    let (x, ctx) = make_var_scalar(3.0);
    assert_eq!(x.value(&ctx).unwrap()[(0, 0)].to_bits(), 3.0_f64.to_bits());
}

#[test]
fn test_eval_constant() {
    let c = constant(5.0);
    let (_, ctx) = make_var_scalar(0.0);
    assert_eq!(c.value(&ctx).unwrap()[(0, 0)].to_bits(), 5.0_f64.to_bits());
}

#[test]
fn test_eval_matmul_preserves_declared_shapes() -> Result<()> {
    for (a_shape, a_values, b_shape, b_values, expected_values) in [
        (
            Shape::vector(3),
            vec![1.0, 2.0, 3.0],
            Shape::vector(3),
            vec![4.0, 5.0, 6.0],
            vec![32.0],
        ),
        (
            Shape::vector(2),
            vec![2.0, 3.0],
            Shape::matrix(2, 3),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            vec![14.0, 19.0, 24.0],
        ),
        (
            Shape::vector(1),
            vec![2.0],
            Shape::matrix(1, 2),
            vec![2.0, 3.0],
            vec![4.0, 6.0],
        ),
        (
            Shape::matrix(2, 3),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            Shape::vector(3),
            vec![1.0, 2.0, 3.0],
            vec![14.0, 32.0],
        ),
        (
            Shape::matrix(2, 3),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            Shape::matrix(3, 2),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![14.0, 32.0, 32.0, 77.0],
        ),
        (
            Shape::matrix(2, 1),
            vec![2.0, 3.0],
            Shape::scalar(),
            vec![4.0],
            vec![8.0, 12.0],
        ),
    ] {
        let a = variable(a_shape.clone());
        let b = variable(b_shape.clone());
        let expression = matmul(&a, &b);
        let shape = expression.shape();
        let expected = DMatrix::from_vec(shape.rows(), shape.cols(), expected_values);
        for sparse in [false, true] {
            let values = |shape: &Shape, values: Vec<f64>| {
                let matrix = DMatrix::from_vec(shape.rows(), shape.cols(), values);
                if sparse {
                    Array::Sparse(crate::sparse::dense_to_csc(&matrix))
                } else if shape.is_scalar() {
                    Array::Scalar(matrix[(0, 0)])
                } else {
                    Array::Dense(matrix)
                }
            };
            let ctx = TestCtx(HashMap::from([
                (a.id(), values(&a_shape, a_values.clone())),
                (b.id(), values(&b_shape, b_values.clone())),
            ]));
            let actual = expression.value(&ctx)?;
            if shape.is_scalar() {
                assert!(matches!(actual, Array::Scalar(_)));
            }
            let actual = affine::arr_to_dense(actual);
            assert_eq!(actual.shape(), expected.shape());
            assert!((actual - &expected).norm() < 1e-12);
            if shape.is_vector() {
                let reduced = sum_axis(&expression, 0).value(&ctx)?;
                assert!((reduced.as_scalar()? - expected.sum()).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn test_eval_matmul_rejects_incompatible_shapes() {
    for (a_shape, b_shape) in [
        (Shape::vector(2), Shape::vector(3)),
        (Shape::matrix(2, 2), Shape::vector(3)),
        (Shape::scalar(), Shape::matrix(1, 1)),
    ] {
        let a = variable(a_shape.clone());
        let b = variable(b_shape.clone());
        let ctx = TestCtx(HashMap::from([
            (
                a.id(),
                Array::Dense(DMatrix::zeros(a_shape.rows(), a_shape.cols())),
            ),
            (
                b.id(),
                Array::Dense(DMatrix::zeros(b_shape.rows(), b_shape.cols())),
            ),
        ]));
        assert!(matches!(
            matmul(&a, &b).value(&ctx),
            Err(CvxError::InvalidProblem(_))
        ));
    }

    let a = variable(2);
    let b = variable(2);
    for (rows_a, cols_a, rows_b, cols_b) in [(1, 2, 2, 1), (2, 1, 1, 2)] {
        let ctx = TestCtx(HashMap::from([
            (a.id(), Array::Dense(DMatrix::zeros(rows_a, cols_a))),
            (b.id(), Array::Dense(DMatrix::zeros(rows_b, cols_b))),
        ]));
        assert!(matches!(
            matmul(&a, &b).value(&ctx),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_eval_matmul_rejects_mismatched_outer_dimensions() {
    let ctx = TestCtx(HashMap::new());
    // Supply a 1 x 1 value for a nonscalar variable. The inner dimensions still agree.
    for expr in [
        matmul(&variable((3, 1)), &ones((1, 2))),
        matmul(&ones((2, 1)), &variable((1, 3))),
    ] {
        let result = expr.eval_with(|child| match child.kind() {
            ExprKind::Variable(_) => Ok(Array::Scalar(1.0)),
            _ => child.value(&ctx),
        });
        assert!(matches!(result, Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn test_eval_rejects_mismatched_compound_operand_shape() {
    let (vector, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
    let operand = reshape(&ones(3), 3);
    for expr in direct_elementwise(&operand, &constant(2.0))
        .into_iter()
        .chain([
            diag(&operand),
            matmul(&operand, &vector),
            matmul(&vector, &operand),
            // Both evaluated operands are 1 x 1, so their inner dimensions agree.
            matmul(&operand, &operand),
        ])
    {
        let result = expr.eval_with(|child| match child.kind() {
            ExprKind::Reshape(..) => Ok(Array::Scalar(1.0)),
            _ => child.value(&ctx),
        });
        assert!(matches!(result, Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn test_eval_diag_preserves_input_shape() {
    for (shape, entries, expected) in [
        (Shape::scalar(), vec![2.0], DMatrix::from_element(1, 1, 2.0)),
        (Shape::vector(0), vec![], DMatrix::zeros(0, 0)),
        (
            Shape::vector(2),
            vec![2.0, 3.0],
            DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![2.0, 3.0])),
        ),
        (
            Shape::matrix(2, 1),
            vec![2.0, 3.0],
            DMatrix::from_element(1, 1, 2.0),
        ),
        (
            Shape::matrix(1, 2),
            vec![2.0, 3.0],
            DMatrix::from_element(1, 1, 2.0),
        ),
        (
            Shape::matrix(2, 2),
            vec![2.0, 3.0, 4.0, 5.0],
            DMatrix::from_vec(2, 1, vec![2.0, 5.0]),
        ),
    ] {
        let matrix = DMatrix::from_vec(shape.rows(), shape.cols(), entries);
        let x = variable(shape.clone());
        let mut values = vec![
            Array::Sparse(crate::sparse::dense_to_csc(&matrix)),
            Array::Dense(matrix),
        ];
        if shape.is_scalar() {
            values.push(Array::Scalar(2.0));
        }
        for value in values {
            let ctx = TestCtx(HashMap::from([(x.id(), value)]));
            let Array::Dense(actual) = diag(&x).value(&ctx).unwrap() else {
                panic!("diag should return a dense array");
            };
            assert_eq!(actual.shape(), expected.shape());
            assert!((actual - &expected).norm() < 1e-12);
        }
    }
}

#[test]
fn test_eval_trace_rectangular_matrices() -> Result<()> {
    let ctx = TestCtx(HashMap::new());
    for (rows, cols, expected) in [
        (1, 1, 2.0),
        (2, 1, 2.0),
        (1, 2, 2.0),
        (2, 3, 4.0),
        (3, 2, 4.0),
    ] {
        let matrix = DMatrix::from_element(rows, cols, 2.0);
        for expression in [
            constant(crate::sparse::dense_to_csc(&matrix)),
            constant(matrix),
        ] {
            let actual = trace(&expression).value(&ctx)?.as_scalar()?;
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn test_eval_add_scalars() -> Result<()> {
    let (x, ctx) = make_var_scalar(3.0);
    let expr = x.clone() + constant(2.0);
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 5.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_neg() -> Result<()> {
    let (x, ctx) = make_var_scalar(3.0);
    let expr = -&x;
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v + 3.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_mul_scalar() -> Result<()> {
    let (x, ctx) = make_var_scalar(4.0);
    let expr = &x * 2.5;
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 10.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_promote_scalar_to_matrix() {
    let (x, ctx) = make_var_scalar(2.0);
    let value = promote(&x, (2, 3)).value(&ctx).unwrap();

    if let Array::Dense(m) = value {
        assert_eq!(m.nrows(), 2);
        assert_eq!(m.ncols(), 3);
        assert!(m.iter().all(|v| (*v - 2.0).abs() < 1e-10));
    } else {
        panic!("expected dense promoted value");
    }
}

#[test]
fn test_eval_scalar_like_broadcast_add_sub_mul() -> Result<()> {
    let matrix = constant(DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]));
    let row_scalar = constant(vec![10.0]);
    let matrix_scalar = constant(DMatrix::from_row_slice(1, 1, &[2.0]));
    let (_, ctx) = make_var_scalar(0.0);

    let add_value = (&row_scalar + &matrix).value(&ctx)?;
    let sub_value = (&matrix - &row_scalar).value(&ctx)?;
    let mul_value = (&matrix_scalar * &matrix).value(&ctx)?;

    if let (Array::Dense(add), Array::Dense(sub), Array::Dense(mul)) =
        (add_value, sub_value, mul_value)
    {
        assert_eq!(add[(0, 0)], 11.0);
        assert_eq!(add[(1, 1)], 14.0);
        assert_eq!(sub[(0, 0)], -9.0);
        assert_eq!(sub[(1, 1)], -6.0);
        assert_eq!(mul[(0, 0)], 2.0);
        assert_eq!(mul[(1, 1)], 8.0);
    } else {
        panic!("expected dense broadcast values");
    }
    Ok(())
}

#[test]
fn test_eval_row_broadcast_add_sub_mul() -> Result<()> {
    let matrix = constant(DMatrix::from_row_slice(
        2,
        3,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ));
    let row = constant(DMatrix::from_row_slice(1, 3, &[10.0, 20.0, 30.0]));
    let (_, ctx) = make_var_scalar(0.0);

    let add_value = (&row + &matrix).value(&ctx)?;
    let sub_value = (&matrix - &row).value(&ctx)?;
    let mul_value = (&row * &matrix).value(&ctx)?;

    if let (Array::Dense(add), Array::Dense(sub), Array::Dense(mul)) =
        (add_value, sub_value, mul_value)
    {
        assert_eq!(add[(0, 0)], 11.0);
        assert_eq!(add[(1, 0)], 14.0);
        assert_eq!(add[(0, 2)], 33.0);
        assert_eq!(sub[(0, 1)], -18.0);
        assert_eq!(sub[(1, 2)], -24.0);
        assert_eq!(mul[(0, 0)], 10.0);
        assert_eq!(mul[(1, 1)], 100.0);
        assert_eq!(mul[(0, 2)], 90.0);
    } else {
        panic!("expected dense row broadcast values");
    }
    Ok(())
}

#[test]
fn test_eval_column_broadcast_add_sub_mul() -> Result<()> {
    let matrix = constant(DMatrix::from_row_slice(
        2,
        3,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ));
    let col = constant(DMatrix::from_row_slice(2, 1, &[10.0, 20.0]));
    let (_, ctx) = make_var_scalar(0.0);

    let add_value = (&matrix + &col).value(&ctx)?;
    let sub_value = (&matrix - &col).value(&ctx)?;
    let mul_value = (&col * &matrix).value(&ctx)?;

    if let (Array::Dense(add), Array::Dense(sub), Array::Dense(mul)) =
        (add_value, sub_value, mul_value)
    {
        assert_eq!(add[(0, 0)], 11.0);
        assert_eq!(add[(1, 0)], 24.0);
        assert_eq!(add[(0, 2)], 13.0);
        assert_eq!(sub[(0, 1)], -8.0);
        assert_eq!(sub[(1, 2)], -14.0);
        assert_eq!(mul[(0, 0)], 10.0);
        assert_eq!(mul[(1, 1)], 100.0);
        assert_eq!(mul[(1, 2)], 120.0);
    } else {
        panic!("expected dense column broadcast values");
    }
    Ok(())
}

#[test]
#[should_panic(expected = "cannot broadcast shapes (2, 3) and (3, 2)")]
fn test_eval_incompatible_broadcast_panics_at_construction() {
    let a = constant(DMatrix::zeros(2, 3));
    let b = constant(DMatrix::zeros(3, 2));

    let _ = &a + &b;
}

#[test]
fn test_eval_norm2() -> Result<()> {
    let (x, ctx) = make_var_vec(vec![3.0, 4.0]);
    let expr = norm2(&x);
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 5.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_singleton_norm2_preserves_extreme_magnitudes() -> Result<()> {
    for value in [-1e200, 1e-200] {
        let (x, ctx) = make_var_vec(vec![value, 0.0]);
        for input in [x, reshape(&constant(vec![value, 0.0]), 2)] {
            for singleton in [
                slice(&input, 0, 1),
                select(
                    &reshape(&input, (2, 1)),
                    AxisIndex::Slice(0, 1),
                    AxisIndex::All,
                ),
            ] {
                let norm = norm2(&singleton).value(&ctx)?.as_scalar()?;
                assert!((norm / value.abs() - 1.0).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn test_eval_singleton_norm_inf_preserves_nan() -> Result<()> {
    let (x, ctx) = make_var_vec(vec![f64::NAN]);
    for input in [
        x,
        reshape(&constant(vec![f64::NAN]), 1),
        log(&reshape(&constant(vec![-1.0]), 1)),
    ] {
        for singleton in [slice(&input, 0, 1), slice(&reshape(&input, (1, 1)), 0, 1)] {
            assert!(norm_inf(&singleton).value(&ctx)?.as_scalar()?.is_nan());
        }
    }
    Ok(())
}

#[test]
fn dense_result_sizes_are_checked_before_evaluation() {
    let n = isize::MAX as usize / size_of::<f64>();
    let column = constant(nalgebra_sparse::CscMatrix::zeros(n, 1));
    let pair = hstack(vec![column.clone(), column.clone()]);
    let vector = variable(n);
    let ctx = TestCtx(HashMap::from([(
        vector.id(),
        column.constant_value().unwrap().clone(),
    )]));
    for expr in [
        matmul(&sum_axis(&pair, 0), &ones(2)),
        pair,
        vstack(vec![column.clone(), column]),
        sum_axis(&zeros((0, n + 1)), 0),
        sum_axis(&zeros((n + 1, 0)), 1),
        diag(&vector),
    ] {
        assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        assert!(evaluate_constant(&expr).is_none());
        let problem = Problem::minimize(sum(&expr));
        // The expressions are affine even though their dense results cannot be stored.
        assert!(problem.is_dcp());
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn sparse_reductions_use_only_stored_entries() -> Result<()> {
    let rows = isize::MAX as usize / size_of::<f64>();
    let matrix = nalgebra_sparse::CscMatrix::try_from_csc_data(
        rows,
        2,
        vec![0, 2, 3],
        vec![0, rows - 1, rows - 1],
        vec![-3.0, 4.0, -5.0],
    )
    .unwrap();
    let x = constant(matrix.clone());
    let y = variable((rows, 2));
    let ctx = TestCtx(HashMap::from([(y.id(), Array::Sparse(matrix))]));
    for expr in [
        sum_axis(&x, 0),
        sum_axis(&y, 0),
        &x + &x,
        &y + &y,
        &x * &x,
        &y * &x,
        -&x,
        -&y,
    ] {
        assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
        assert!(evaluate_constant(&expr).is_none());
    }
    for (expr, bound, expected) in [
        (norm(&x, 1.0), norm(&y, 1.0), 7.0),
        (norm(&x, f64::INFINITY), norm(&y, f64::INFINITY), 9.0),
        (sum(&x), sum(&y), -4.0),
        (sum_squares(&x), sum_squares(&y), 50.0),
        (
            quad_over_lin(&x, &constant(2.0)),
            quad_over_lin(&y, &constant(2.0)),
            25.0,
        ),
    ] {
        assert!((expr.value(&ctx)?.as_scalar()? - expected).abs() < 1e-12);
        assert!((bound.value(&ctx)?.as_scalar()? - expected).abs() < 1e-12);
        let Some(ConstantEvaluation::Value(folded)) = evaluate_constant(&expr) else {
            panic!("expected a finite scalar reduction");
        };
        assert!((folded.as_scalar()? - expected).abs() < 1e-12);
        let compiled = Problem::minimize(expr).compile()?;
        assert!((compiled.objective_offset() - expected).abs() < 1e-12);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!((solution.value.unwrap() - expected).abs() < 1e-12);
    }
    // A variable denominator requires a dense cone formulation.
    let problem = Problem::minimize(quad_over_lin(&x, &variable(())));
    assert!(matches!(
        problem.compile(),
        Err(CvxError::InvalidProblem(_))
    ));
    Ok(())
}

#[test]
fn test_eval_matrix_norms_preserve_nonfinite_entries() -> Result<()> {
    let ctx = TestCtx(HashMap::new());
    for (first, last) in [
        (f64::NAN, 3.0),
        (f64::INFINITY, f64::NAN),
        (1.0, f64::NEG_INFINITY),
    ] {
        let matrix = DMatrix::from_vec(2, 2, vec![first, 0.0, 2.0, last]);
        for x in [
            constant(matrix.clone()),
            constant(crate::sparse::dense_to_csc(&matrix)),
        ] {
            for expr in [norm_inf(&x), norm(&x, 1.0), norm(&x, f64::INFINITY)] {
                let value = expr.value(&ctx)?.as_scalar()?;
                if first.is_nan() || last.is_nan() {
                    assert!(value.is_nan());
                } else {
                    assert_eq!(value, f64::INFINITY);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_eval_norm1() -> Result<()> {
    let (x, ctx) = make_var_vec(vec![-1.0, 2.0, -3.0]);
    let expr = norm1(&x);
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 6.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_sum() -> Result<()> {
    let (x, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
    let expr = sum(&x);
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 6.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_cumsum_matrix_axes() {
    let values = DMatrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let x = variable((2, 3));
    let ctx = TestCtx(HashMap::from([(x.id(), Array::Dense(values.clone()))]));
    for input in [
        x,
        constant(values.clone()),
        constant(crate::sparse::dense_to_csc(&values)),
    ] {
        for (expression, entries) in [
            (cumsum(&input), vec![1.0, 3.0, 3.0, 7.0, 5.0, 11.0]),
            (cumsum_axis(&input, 0), vec![1.0, 3.0, 3.0, 7.0, 5.0, 11.0]),
            (cumsum_axis(&input, 1), vec![1.0, 2.0, 4.0, 6.0, 9.0, 12.0]),
        ] {
            assert_eq!(expression.shape(), input.shape());
            let actual = affine::arr_to_dense(expression.value(&ctx).unwrap());
            assert_eq!(actual.shape(), (2, 3));
            let expected = DMatrix::from_vec(2, 3, entries);
            assert!((actual - expected).norm() < 1e-12);
        }
    }
}

#[test]
fn test_eval_rejects_invalid_sum_axis_before_indexing() {
    let ctx = TestCtx(HashMap::new());
    let sum = Expr::new(ExprKind::Sum(reshape(&ones(2), 2), Some(1)));
    let indexed = Expr::new(ExprKind::Index(sum.clone(), crate::expr::IndexSpec::all()));
    for expr in [sum, indexed] {
        assert!(matches!(expr.value(&ctx), Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn test_eval_cumsum_rejects_invalid_direct_axis() {
    let (x, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
    for input in [x, constant(vec![1.0, 2.0, 3.0])] {
        let expression = Expr::new(ExprKind::Cumsum(input, Some(2)));
        assert!(matches!(
            expression.value(&ctx),
            Err(CvxError::InvalidProblem(_))
        ));
    }
}

#[test]
fn test_eval_singleton_selections_preserve_axes() {
    for shape in [Shape::vector(4), Shape::matrix(2, 2)] {
        let x = variable(shape.clone());
        let values = DMatrix::from_vec(shape.rows(), shape.cols(), vec![2.0, 0.0, 5.0, 7.0]);
        for sparse in [false, true] {
            let (value, constant) = if sparse {
                let values = crate::sparse::dense_to_csc(&values);
                (Array::Sparse(values.clone()), constant(values))
            } else {
                (Array::Dense(values.clone()), constant(values.clone()))
            };
            let ctx = TestCtx(HashMap::from([(x.id(), value)]));
            for input in [x.clone(), reshape(&constant, shape.clone())] {
                let mut cases = Vec::new();
                if shape.is_vector() {
                    for (i, expected) in [(1, 0.0), (2, 5.0)] {
                        cases.push((slice(&input, i, i + 1), Shape::vector(1), expected));
                        cases.push((index(&input, i), Shape::scalar(), expected));
                    }
                } else {
                    for (i, j, expected) in [(1, 0, 0.0), (0, 1, 5.0)] {
                        for (row, col, result_shape) in [
                            (AxisIndex::Index(i), AxisIndex::Index(j), Shape::scalar()),
                            (
                                AxisIndex::Index(i),
                                AxisIndex::Slice(j, j + 1),
                                Shape::vector(1),
                            ),
                            (
                                AxisIndex::Slice(i, i + 1),
                                AxisIndex::Index(j),
                                Shape::vector(1),
                            ),
                            (
                                AxisIndex::Slice(i, i + 1),
                                AxisIndex::Slice(j, j + 1),
                                Shape::matrix(1, 1),
                            ),
                        ] {
                            cases.push((select(&input, row, col), result_shape, expected));
                        }
                    }
                }
                for (selection, expected_shape, expected_value) in cases {
                    let mut expressions = vec![(selection.clone(), expected_shape.clone())];
                    if !expected_shape.is_scalar() {
                        expressions.extend([
                            (
                                select(&selection, AxisIndex::All, AxisIndex::All),
                                expected_shape.clone(),
                            ),
                            (slice(&selection, 0, 1), expected_shape.clone()),
                        ]);
                        let indexed_shape = if expected_shape.is_vector() {
                            Shape::scalar()
                        } else {
                            Shape::vector(1)
                        };
                        expressions.push((index(&selection, 0), indexed_shape));
                    }
                    for (expression, expected_shape) in expressions {
                        assert_eq!(expression.shape(), expected_shape);
                        let value = expression.value(&ctx).unwrap();
                        if expected_shape.is_scalar() {
                            assert!(matches!(value, Array::Scalar(_)));
                        } else {
                            let Array::Dense(matrix) = &value else {
                                panic!("expected a dense singleton for {expected_shape}");
                            };
                            assert_eq!(matrix.shape(), (1, 1));
                        }
                        assert!((value[(0, 0)] - expected_value).abs() < 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn test_eval_empty_slices_and_affine_transforms() -> Result<()> {
    for shape in [Shape::vector(3), Shape::matrix(3, 2)] {
        let x = variable(shape.clone());
        let values = DMatrix::from_element(shape.rows(), shape.cols(), 2.0);
        let ctx = TestCtx(HashMap::from([(x.id(), Array::Dense(values.clone()))]));
        let constant_input = reshape(&constant(values), shape.clone());
        for input in [x, constant_input] {
            let slice_shape = if shape.is_vector() {
                Shape::vector(0)
            } else {
                Shape::matrix(0, 2)
            };
            let mut cases: Vec<_> = [0, 1, 3]
                .into_iter()
                .map(|endpoint| (slice(&input, endpoint, endpoint), slice_shape.clone()))
                .collect();
            if shape.is_matrix() {
                cases.extend([
                    (slice_cols(&input, 2, 2), Shape::matrix(3, 0)),
                    (
                        select(&input, AxisIndex::Slice(1, 1), AxisIndex::Slice(2, 2)),
                        Shape::matrix(0, 0),
                    ),
                    (
                        select(&input, AxisIndex::Index(1), AxisIndex::Slice(2, 2)),
                        Shape::vector(0),
                    ),
                    (
                        select(&input, AxisIndex::Slice(1, 1), AxisIndex::Index(1)),
                        Shape::vector(0),
                    ),
                ]);
            }
            for (empty, expected) in cases {
                assert_eq!(empty.shape(), expected);
                assert_eq!(empty.shape().size(), 0);
                for expr in [
                    empty.clone(),
                    &empty + constant(2.0),
                    2.0 * &empty,
                    flatten(&empty),
                    reshape(&empty, (0, 2)),
                ] {
                    let value = affine::arr_to_dense(expr.value(&ctx)?);
                    assert_eq!(value.shape(), (expr.shape().rows(), expr.shape().cols()));
                    assert_eq!(value.len(), 0);
                    assert!(sum(&expr).value(&ctx)?.as_scalar()?.abs() < 1e-12);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_eval_empty_matrix_axis_sums() {
    let x = variable((3, 2));
    let values = DMatrix::from_element(3, 2, 2.0);
    let ctx = TestCtx(HashMap::from([(x.id(), Array::Dense(values.clone()))]));
    for input in [x, constant(values)] {
        for empty in [
            slice(&input, 1, 1),
            slice_cols(&input, 2, 2),
            select(&input, AxisIndex::Slice(1, 1), AxisIndex::Slice(2, 2)),
        ] {
            for (axis, length) in [(0, empty.shape().cols()), (1, empty.shape().rows())] {
                let reduced = sum_axis(&empty, axis);
                assert_eq!(reduced.shape(), Shape::vector(length));
                let values = affine::arr_to_dense(reduced.value(&ctx).unwrap());
                assert_eq!(values.shape(), (length, 1));
                assert!(values.iter().all(|value| value.abs() < 1e-12));
            }
        }
    }
}

#[test]
fn test_eval_matrix_first_axis_slice() {
    let x = constant(DMatrix::from_row_slice(
        3,
        4,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    ));
    let (_, ctx) = make_var_scalar(0.0);
    let value = slice(&x, 0, 2).value(&ctx).unwrap();

    if let Array::Dense(m) = value {
        assert_eq!(m.nrows(), 2);
        assert_eq!(m.ncols(), 4);
        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(1, 0)], 5.0);
        assert_eq!(m[(0, 3)], 4.0);
        assert_eq!(m[(1, 3)], 8.0);
    } else {
        panic!("expected dense matrix");
    }
}

#[test]
fn test_eval_matrix_first_axis_index() {
    let x = constant(DMatrix::from_row_slice(
        3,
        4,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    ));
    let (_, ctx) = make_var_scalar(0.0);
    let value = index(&x, 1).value(&ctx).unwrap();

    if let Array::Dense(m) = value {
        assert_eq!(m.nrows(), 4);
        assert_eq!(m.ncols(), 1);
        assert_eq!(m[(0, 0)], 5.0);
        assert_eq!(m[(1, 0)], 6.0);
        assert_eq!(m[(2, 0)], 7.0);
        assert_eq!(m[(3, 0)], 8.0);
    } else {
        panic!("expected dense vector");
    }
}

#[test]
fn test_eval_matrix_column_index() {
    let x = constant(DMatrix::from_row_slice(
        3,
        4,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    ));
    let (_, ctx) = make_var_scalar(0.0);
    let value = index_col(&x, 2).value(&ctx).unwrap();

    if let Array::Dense(m) = value {
        assert_eq!(m.nrows(), 3);
        assert_eq!(m.ncols(), 1);
        assert_eq!(m[(0, 0)], 3.0);
        assert_eq!(m[(1, 0)], 7.0);
        assert_eq!(m[(2, 0)], 11.0);
    } else {
        panic!("expected dense vector");
    }
}

#[test]
fn test_eval_matrix_scalar_select() -> Result<()> {
    let x = constant(DMatrix::from_row_slice(
        3,
        4,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    ));
    let (_, ctx) = make_var_scalar(0.0);
    let value = select(&x, AxisIndex::Index(1), AxisIndex::Index(2)).value(&ctx)?;

    assert!(matches!(value, Array::Scalar(_)));
    assert_eq!(value.as_scalar()?.to_bits(), 7.0_f64.to_bits());
    Ok(())
}

#[test]
fn test_eval_matrix_rectangular_select() {
    let x = constant(DMatrix::from_row_slice(
        3,
        4,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    ));
    let (_, ctx) = make_var_scalar(0.0);
    let value = select(&x, AxisIndex::Slice(0, 2), AxisIndex::Slice(1, 3))
        .value(&ctx)
        .unwrap();

    if let Array::Dense(m) = value {
        assert_eq!(m.nrows(), 2);
        assert_eq!(m.ncols(), 2);
        assert_eq!(m[(0, 0)], 2.0);
        assert_eq!(m[(1, 0)], 6.0);
        assert_eq!(m[(0, 1)], 3.0);
        assert_eq!(m[(1, 1)], 7.0);
    } else {
        panic!("expected dense matrix");
    }
}

#[test]
fn test_eval_matrix_column_slice() {
    let x = constant(DMatrix::from_row_slice(
        3,
        4,
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    ));
    let (_, ctx) = make_var_scalar(0.0);
    let value = slice_cols(&x, 1, 3).value(&ctx).unwrap();

    if let Array::Dense(m) = value {
        assert_eq!(m.nrows(), 3);
        assert_eq!(m.ncols(), 2);
        assert_eq!(m[(0, 0)], 2.0);
        assert_eq!(m[(1, 0)], 6.0);
        assert_eq!(m[(2, 0)], 10.0);
        assert_eq!(m[(0, 1)], 3.0);
        assert_eq!(m[(1, 1)], 7.0);
        assert_eq!(m[(2, 1)], 11.0);
    } else {
        panic!("expected dense matrix");
    }
}

#[test]
fn test_eval_sum_squares() -> Result<()> {
    let (x, ctx) = make_var_vec(vec![1.0, 2.0, 3.0]);
    let expr = sum_squares(&x);
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 14.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_abs() -> Result<()> {
    let (x, ctx) = make_var_scalar(-5.0);
    let expr = abs(&x);
    let v = expr.value(&ctx)?.as_scalar()?;
    assert!((v - 5.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_eval_exp_log() -> Result<()> {
    let (x, ctx) = make_var_scalar(1.0);
    let e = exp(&x);
    let ev = e.value(&ctx)?.as_scalar()?;
    assert!((ev - std::f64::consts::E).abs() < 1e-10);
    let l = log(&x);
    let lv = l.value(&ctx)?.as_scalar()?;
    assert!(lv.abs() < 1e-10);
    Ok(())
}

#[test]
fn addition_preserves_operand_grouping() -> Result<()> {
    let (x, ctx) = make_var_scalar(1.0);
    let large = constant(1e20);
    let left = (&x + &large) + (-&large);
    let right = &x + (&large + (-&large));
    assert!(left.value(&ctx)?.as_scalar()?.abs() < 1e-12);
    assert!((right.value(&ctx)?.as_scalar()? - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn test_eval_long_addition_chain() -> Result<()> {
    let (x, ctx) = make_var_scalar(2.0);
    for objective in [
        (0..400).fold(constant(0.0), |total, _| total + &x),
        (0..400).fold(constant(0.0), |total, _| &x + total),
    ] {
        assert!((objective.value(&ctx)?.as_scalar()? - 800.0).abs() < 1e-12);
        let problem = Problem::minimize(objective).subject_to([x.eq(1.0)]);
        let solution = problem.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!((solution.value.unwrap() - 400.0).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn test_eval_long_product_chain() -> Result<()> {
    let (x, ctx) = make_var_scalar(2.0);
    let expected = 2.0 * 0.99_f64.powi(400);
    for product in [
        (0..400).fold(x.clone(), |v, _| v * 0.99),
        (0..400).fold(x, |v, _| 0.99 * v),
    ] {
        assert!((product.value(&ctx)?.as_scalar()? - expected).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn test_eval_with_solution() -> Result<()> {
    let x = variable(());
    let obj = &x * 2.0;
    let solution = Problem::minimize(x.clone())
        .subject_to([x.ge(3.0)])
        .solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    // x ~= 3.0, so 2*x ~= 6.0
    let v = obj.value(&solution)?.as_scalar()?;
    assert!((v - 6.0).abs() < 1e-4);
    Ok(())
}
