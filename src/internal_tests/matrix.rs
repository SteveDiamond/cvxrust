/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::TOL;
use crate::expr::{ExprKind, IndexSpec};
use crate::prelude::*;
use nalgebra::DMatrix;

#[test]
fn incompatible_stack_operands_return_errors() -> Result<()> {
    let context = Problem::minimize(constant(0.0)).solve()?;
    assert_eq!(context.status, SolveStatus::Optimal);
    for expr in [
        Expr::new(ExprKind::HStack(vec![ones(2), ones(3)])),
        Expr::new(ExprKind::VStack(vec![ones((1, 2)), ones((1, 3))])),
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
    let matrix = ones((2, 3));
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
        let row = Expr::new(ExprKind::Index(matrix.clone(), spec.clone()));
        assert!(matches!(
            row.value(&context),
            Err(CvxError::InvalidProblem(_))
        ));
        let nested = Expr::new(ExprKind::Index(row.clone(), IndexSpec::all()));
        let indexed_var = Expr::new(ExprKind::Index(variable((2, 3)), spec));
        for problem in [
            Problem::minimize(sum(&diag(&row))),
            Problem::minimize(sum(&nested)),
            Problem::minimize(constant(0.0)).subject_to([sum(&indexed_var).eq(0.0)]),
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
        Expr::new(ExprKind::Sum(x.clone(), Some(1))),
        Expr::new(ExprKind::Index(x, bad_range)),
    ] {
        let quadratic = Problem::minimize(quad_form(&source, &eye(2)));
        assert!(!quadratic.is_dcp());
        let indexed = Expr::new(ExprKind::Index(source, IndexSpec::all()));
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
    let column = constant(DMatrix::from_vec(3, 1, vec![1.0, 2.0, 3.0]));
    let solution = Problem::minimize(constant(0.0))
        .subject_to([x.eq(column.clone())])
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
        let objective = sum(&Expr::new(ExprKind::Index(source, spec)));
        assert!((objective.value(&solution)?.as_scalar()? - expected).abs() < TOL);
        let result = Problem::minimize(objective)
            .subject_to([x.eq(column.clone())])
            .solve()?;
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.value.unwrap() - expected).abs() < TOL);
    }
    Ok(())
}

#[test]
fn test_broadcast_rows_and_columns_into_empty_slices() {
    let x = variable((2, 3));
    for (empty, source_shape) in [
        (slice(&x, 1, 1), Shape::matrix(1, 3)),
        (slice_cols(&x, 2, 2), Shape::matrix(2, 1)),
    ] {
        for source in [
            constant(DMatrix::from_vec(
                source_shape.rows(),
                source_shape.cols(),
                vec![2.0; source_shape.size()],
            )),
            variable(source_shape),
        ] {
            for expression in [
                &empty + &source,
                &source + &empty,
                Expr::new(ExprKind::Add(empty.clone(), source.clone())),
                Expr::new(ExprKind::Add(source.clone(), empty.clone())),
            ] {
                assert_eq!(expression.shape(), empty.shape());
                let solution = Problem::minimize(sum(&expression))
                    .subject_to([x.eq(1.0), source.eq(2.0)])
                    .solve()
                    .unwrap();
                assert_eq!(solution.status, SolveStatus::Optimal);
                assert!(solution.value.unwrap().abs() < TOL);
                let value = expression.value(&solution).unwrap();
                assert_eq!(value.shape().rows(), empty.shape().rows());
                assert_eq!(value.shape().cols(), empty.shape().cols());
                assert_eq!(value.size(), 0);
            }
        }
    }
}
