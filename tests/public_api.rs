/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Public modeling, compilation, and solution access from a downstream crate.

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;
use cvxrust::{CompiledProblem, Cone, ConstantInput};
use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

#[test]
fn constants_retain_rank_and_storage() {
    fn check(value: impl ConstantInput, shape: Shape) {
        assert_eq!(cvxrust::constant(value).shape(), shape);
    }
    check(2, Shape::scalar());
    check(2.0, Shape::scalar());
    check(vec![1.0, 2.0], Shape::vector(2));
    check(&[1.0, 2.0][..], Shape::vector(2));
    check(DMatrix::zeros(2, 1), Shape::matrix(2, 1));
    check(CscMatrix::zeros(2, 1), Shape::matrix(2, 1));
    for n in [0, 1, 3] {
        assert_eq!(zeros(n).shape(), Shape::vector(n));
        assert_eq!(ones(n).shape(), Shape::vector(n));
        assert_eq!(zeros((n, 1)).shape(), Shape::matrix(n, 1));
        assert_eq!(ones((n, 1)).shape(), Shape::matrix(n, 1));
    }
    let dense: Expr = DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).into();
    let sparse: Expr = CscMatrix::identity(2).into();
    assert_abs_diff_eq!(dense.constant_value().unwrap()[(0, 1)], 3.0);
    assert!(matches!(sparse.constant_value(), Some(Array::Sparse(_))));
    assert_eq!(index_col(&dense, 0).shape(), Shape::vector(2));
    assert_eq!(slice_cols(&dense, 0, 1).shape(), Shape::matrix(2, 1));
}

#[test]
fn compiled_quadratic_data_follows_clarabel_conventions() -> Result<()> {
    let x = variable(2);
    let (x0, x1) = (index(&x, 0), index(&x, 1));
    let residual = &x0 + 2.0 * &x1 - constant(3.0);
    let compiled = Problem::minimize(sum_squares(&residual))
        .subject_to([(&x0 - &x1).le(4.0)])
        .compile()?;

    // Only the upper triangle of P is stored for (1/2) x^T P x.
    assert_abs_diff_eq!(
        DMatrix::from(compiled.p()),
        DMatrix::from_row_slice(2, 2, &[2.0, 4.0, 0.0, 8.0]),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(compiled.q(), &[-6.0, -12.0][..], epsilon = 1e-12);
    assert_abs_diff_eq!(compiled.objective_offset(), 9.0, epsilon = 1e-12);
    assert_abs_diff_eq!(
        DMatrix::from(compiled.a()),
        DMatrix::from_row_slice(1, 2, &[1.0, -1.0]),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(compiled.b(), &[4.0][..], epsilon = 1e-12);
    assert_eq!(compiled.cones(), &[Cone::Nonnegative(1)]);
    Ok(())
}

#[test]
fn compiled_sums_reduce_sparse_columns() -> Result<()> {
    let x = variable(3);
    let a = constant(DMatrix::from_row_slice(
        2,
        3,
        &[2.0, 0.0, -3.0, -2.0, 0.0, 1.0],
    ));
    let terms = matmul(&a, &x) + constant(vec![1.0, 4.0]);
    for objective in [sum(&terms), sum_axis(&terms, 0)] {
        let compiled = Problem::minimize(objective).compile()?;
        assert_abs_diff_eq!(compiled.q(), &[0.0, 0.0, -2.0][..], epsilon = 1e-12);
        assert_abs_diff_eq!(compiled.objective_offset(), 5.0, epsilon = 1e-12);
    }

    // The infinity norm of a single row sums one absolute value per column.
    let n = 4096;
    let row = variable((1, n));
    let compiled = Problem::minimize(norm(&row, f64::INFINITY)).compile()?;
    assert_eq!(compiled.variable_columns(row.id()), Some(0..n));
    assert_abs_diff_eq!(&compiled.q()[..n], &vec![0.0; n][..], epsilon = 1e-12);
    assert_abs_diff_eq!(&compiled.q()[n..], &vec![1.0; n][..], epsilon = 1e-12);
    Ok(())
}

#[test]
fn nonfinite_conic_data_is_rejected_before_solving() {
    let x = variable(());
    for bound in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let problem = Problem::minimize(x.clone()).subject_to([x.ge(bound)]);
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
        assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
    }

    // Finite inputs can overflow when forming P, q, A or the objective offset.
    let large = f64::MAX * &x;
    for problem in [
        Problem::minimize(sum_squares(&large)),
        Problem::minimize(&large + &large),
        Problem::minimize(x.clone()).subject_to([(&large + &large).le(1.0)]),
        Problem::minimize(constant(f64::MAX) + constant(f64::MAX)),
    ] {
        assert!(problem.is_dcp());
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
        assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
    }
}

#[test]
fn sparse_norms_reject_nonfinite_totals_before_solving() {
    for value in [f64::NAN, f64::MAX] {
        let matrix =
            CscMatrix::try_from_csc_data(2, 2, vec![0, 2, 3], vec![0, 1, 1], vec![value; 3])
                .unwrap();
        let x = constant(matrix);
        for order in [1.0, f64::INFINITY] {
            let problem = Problem::minimize(norm(&x, order));
            assert!(matches!(
                problem.compile(),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }
}

#[test]
fn indexing_can_discard_overflowing_reductions() -> Result<()> {
    let rows = isize::MAX as usize / size_of::<f64>();
    let matrix =
        CscMatrix::try_from_csc_data(rows, 2, vec![0, 2, 2], vec![0, rows - 1], vec![f64::MAX; 2])
            .unwrap();
    let x = constant(matrix);
    let dense = constant(DMatrix::from_element(2, 2, f64::MAX));
    for reduced in [
        sum(&x),
        norm(&x, 1.0),
        sum_squares(&x),
        quad_over_lin(&x, &constant(1.0)),
        norm(&dense, 1.0),
        norm(&dense, f64::INFINITY),
        norm(&transpose(&dense), f64::INFINITY),
        norm(&slice(&dense, 0, 1), f64::INFINITY),
        sum(&dense),
        sum_squares(&dense),
        quad_over_lin(&dense, &constant(1.0)),
    ] {
        let problem = Problem::minimize(reduced.clone());
        assert!(matches!(
            problem.compile(),
            Err(CvxError::InvalidProblem(_))
        ));
        let second = index(&vstack(vec![reduced, constant(2.0)]), 1);
        assert_eq!(second.curvature(), Curvature::Constant);
        let compiled = Problem::minimize(second.clone()).compile()?;
        assert_abs_diff_eq!(compiled.objective_offset(), 2.0);
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(second.value(&solution)?.as_scalar()?, 2.0);
        let y = variable(());
        let solution = Problem::maximize(second.clone())
            .subject_to([y.eq(second)])
            .solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(solution.value.unwrap(), 2.0, epsilon = 1e-8);
        assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-8);
    }
    Ok(())
}

#[test]
fn sparse_quadratic_ratio_preserves_the_denominator() -> Result<()> {
    let x = constant(CscMatrix::identity(2));
    let y = variable(());
    let problem = Problem::minimize(quad_over_lin(&x, &y)).subject_to([y.le(2.0)]);
    let compiled = problem.compile()?;
    assert!(compiled.variable_columns(y.id()).is_some());
    let solution = compiled.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert_abs_diff_eq!(y.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-6);
    assert_abs_diff_eq!(solution.value.unwrap(), 1.0, epsilon = 1e-6);

    let malformed = Problem::minimize(quad_over_lin(&x, &ones(2)));
    assert!(matches!(
        malformed.compile(),
        Err(CvxError::InvalidProblem(_))
    ));
    Ok(())
}

#[test]
fn vector_rank_survives_when_constant_folding_is_unavailable() -> Result<()> {
    for excluded in [f64::INFINITY, f64::NAN] {
        let diagonal = diag(&constant(vec![excluded, 2.0]));
        let second = sum(&index_col(&diagonal, 1));
        let x = variable(());
        let compiled = Problem::minimize(x.clone())
            .subject_to([x.ge(&second)])
            .compile()?;
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert_abs_diff_eq!(x.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-6);
        assert_abs_diff_eq!(second.value(&solution)?.as_scalar()?, 2.0, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn ids_identify_nodes_but_only_variables_have_primals() -> Result<()> {
    let x = cvxrust::variable(2);
    let offset = constant(1.0);
    let loss = sum(&x) + &offset;
    for expr in [&x, &offset, &loss] {
        let id: ExprId = expr.id();
        assert_eq!(expr.clone().id(), id);
    }
    assert_ne!(x.id(), variable(2).id());
    assert_ne!(offset.id(), constant(1.0).id());
    assert_ne!(loss.id(), (sum(&x) + &offset).id());

    let problem = Problem::minimize(loss.clone()).subject_to([x.eq(vec![3.0, 4.0])]);
    assert_eq!(problem.variables(), [x.id()]);
    assert_eq!(problem.objective().expr().id(), loss.id());
    let solution = problem.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    assert!(solution.primal(offset.id()).is_none());
    assert!(solution.primal(loss.id()).is_none());
    assert_abs_diff_eq!(
        solution.primal(x.id()).unwrap()[(0, 0)],
        3.0,
        epsilon = 1e-6
    );
    assert_abs_diff_eq!(loss.value(&solution)?.as_scalar()?, 8.0, epsilon = 1e-6);
    Ok(())
}

#[test]
fn custom_context_evaluates_only_bound_variables() -> Result<()> {
    struct Binding(ExprId, Array);
    impl Evaluable for Binding {
        fn primal(&self, id: ExprId) -> Option<&Array> {
            (id == self.0).then_some(&self.1)
        }
    }

    let x = variable(3);
    let ctx = Binding(x.id(), Array::from(&[2.0, 3.0, 4.0][..]));
    let expr = index(&x, 0) + sum(&slice(&x, 1, 3));
    assert_abs_diff_eq!(expr.value(&ctx)?.as_scalar()?, 9.0);
    assert!(variable(3).value(&ctx).is_err());
    assert!(x.value(&Binding(x.id(), Array::from(2.0))).is_err());
    Ok(())
}

#[test]
fn repeated_handles_require_occurrence_ids() -> Result<()> {
    let x = variable(());
    let lower = x.ge(1.0);
    let original: ConstraintId = lower.id();
    let first = Problem::minimize(x.clone()).subject_to([lower.clone()]);
    assert_eq!(first.constraints()[0].id(), original);
    let pair = first.subject_to([lower.clone()]);
    let occurrence = pair.constraints()[0].clone();
    assert_ne!(pair.constraints()[1].id(), occurrence.id());
    let three = pair.subject_to([lower.clone()]);
    assert_eq!(three.constraints()[0].id(), occurrence.id());

    // A handle taken from a previous problem can itself be reused.
    let reused = Problem::minimize(x)
        .subject_to([occurrence.clone(), occurrence.clone()])
        .subject_to([occurrence.clone()]);
    for (problem, ambiguous) in [(three, lower), (reused, occurrence)] {
        let compiled = problem.compile()?;
        let solution = compiled.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(solution.dual(ambiguous.id()).is_none());
        assert!(ambiguous.dual_value(&solution).is_err());
        let mut total = 0.0;
        for (i, c) in problem.constraints().iter().enumerate() {
            let dual = c.dual_value(&solution)?;
            assert!(std::ptr::eq(dual, solution.dual(c.id()).unwrap()));
            let rows = compiled.constraint_rows(i).unwrap();
            assert_eq!(rows.len(), 1);
            assert_abs_diff_eq!(
                dual.as_scalar()?,
                compiled.raw_duals(&solution)?[rows.start]
            );
            total += dual.as_scalar()?;
        }
        assert_abs_diff_eq!(total, 1.0, epsilon = 1e-6);
    }
    Ok(())
}

#[test]
fn matrix_duals_follow_column_major_order_across_cone_groups() -> Result<()> {
    let x = VariableBuilder::new((2, 2)).nonneg().build();
    let t = variable(());
    let weights = DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let lower = x.ge(1.0);
    let equality = t.eq(2.0);
    let problem = Problem::minimize(sum(&(&x * constant(weights.clone()))) + &t)
        .subject_to([lower.clone()])
        .subject_to([equality.clone()]);
    assert!(problem.is_dcp());
    let compiled: CompiledProblem = problem.compile()?;
    let rows = compiled.constraint_rows(0).unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(compiled.constraint_rows(1), Some(0..1));
    assert!(compiled.constraint_rows(2).is_none());
    assert_eq!(compiled.variable_columns(x.id()).unwrap().len(), 4);
    assert_eq!(compiled.a().nrows(), compiled.b().len());
    assert_eq!(compiled.a().ncols(), compiled.q().len());
    assert_eq!(compiled.p().ncols(), compiled.q().len());
    assert!(matches!(compiled.cones().first(), Some(Cone::Zero(1))));
    let solution = compiled.solve_with(Settings::default())?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let dual = lower.dual_value(&solution)?;
    assert_eq!(dual.shape(), Shape::matrix(2, 2));
    let raw = &compiled.raw_duals(&solution)?[rows];
    for (i, &weight) in weights.iter().enumerate() {
        assert_abs_diff_eq!(dual[(i % 2, i / 2)], weight, epsilon = 1e-6);
        assert_abs_diff_eq!(raw[i], weight, epsilon = 1e-6);
    }
    assert_abs_diff_eq!(
        equality.dual_value(&solution)?.as_scalar()?,
        -1.0,
        epsilon = 1e-6
    );
    Ok(())
}

#[test]
fn second_order_cone_dual_includes_the_leading_scalar() -> Result<()> {
    let x = variable(2);
    let ball = Constraint::soc(constant(1.0), x.clone());
    let problem = Problem::maximize(dot(&constant(vec![3.0, 4.0]), &x)).subject_to([ball.clone()]);
    let solution = problem.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let dual = ball.dual_value(&solution)?;
    assert_eq!(dual.shape(), Shape::matrix(3, 1));
    for (i, expected) in [5.0, -3.0, -4.0].into_iter().enumerate() {
        assert_abs_diff_eq!(dual[(i, 0)], expected, epsilon = 1e-6);
    }
    Ok(())
}
