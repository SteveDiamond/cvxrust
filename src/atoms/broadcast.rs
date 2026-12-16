/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Internal broadcasting helpers for atom construction and canonicalization.

use crate::atoms::affine::{matmul, promote};
use crate::expr::{Expr, Shape, ones};

pub(crate) fn broadcast_exprs(lhs: Expr, rhs: Expr) -> (Expr, Expr) {
    let mut exprs = broadcast_elementwise_exprs([lhs, rhs]).1;
    let rhs = exprs.pop().expect("binary broadcast should return rhs");
    let lhs = exprs.pop().expect("binary broadcast should return lhs");
    (lhs, rhs)
}

pub(crate) fn broadcast_to(expr: Expr, expr_shape: &Shape, target_shape: &Shape) -> Option<Expr> {
    if expr_shape == target_shape
        || (expr_shape.rows() == target_shape.rows() && expr_shape.cols() == target_shape.cols())
    {
        return Some(expr);
    }

    if expr_shape.is_scalar_like() {
        return Some(promote(&expr, target_shape.clone()));
    }

    broadcast_2d_to(expr, expr_shape, target_shape)
}

pub(crate) fn broadcast_elementwise_exprs(
    exprs: impl IntoIterator<Item = Expr>,
) -> (Shape, Vec<Expr>) {
    let exprs: Vec<Expr> = exprs.into_iter().collect();
    let target_shape = exprs
        .iter()
        .map(|expr| expr.shape())
        .reduce(|acc, shape| {
            acc.broadcast(&shape)
                .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", acc, shape))
        })
        .expect("elementwise atom requires at least one expression");

    let exprs = exprs
        .into_iter()
        .map(|expr| {
            let expr_shape = expr.shape();
            broadcast_to(expr, &expr_shape, &target_shape).unwrap_or_else(|| {
                panic!("cannot broadcast shape {} to {}", expr_shape, target_shape)
            })
        })
        .collect();

    (target_shape, exprs)
}

fn broadcast_2d_to(expr: Expr, expr_shape: &Shape, target_shape: &Shape) -> Option<Expr> {
    if !expr_shape.is_matrix() || !target_shape.is_matrix() {
        return None;
    }

    if expr_shape.rows() == 1
        && target_shape.rows() != 1
        && expr_shape.cols() == target_shape.cols()
    {
        let left = ones((target_shape.rows(), 1));
        return Some(matmul(&left, &expr));
    }

    if expr_shape.cols() == 1
        && target_shape.cols() != 1
        && expr_shape.rows() == target_shape.rows()
    {
        let right = ones((1, target_shape.cols()));
        return Some(matmul(&expr, &right));
    }

    None
}

#[cfg(test)]
mod tests {
    use crate::expr::ExprKind;
    use crate::prelude::*;
    use crate::problem::tests::{TOL, solve};
    use crate::sparse::csc_from_triplets;
    use approx::assert_abs_diff_eq;
    use nalgebra::DMatrix;

    #[test]
    fn direct_arithmetic_objectives_broadcast_scalar_constants() {
        let x = variable(2);
        for scalar in [
            constant(2.0),
            constant(DMatrix::from_vec(1, 1, vec![2.0])),
            constant(csc_from_triplets(1, 1, vec![0], vec![0], vec![2.0])),
        ] {
            for (a, b) in [(x.clone(), scalar.clone()), (scalar, x.clone())] {
                for (expr, expected) in [
                    (Expr::new(ExprKind::Add(a.clone(), b.clone())), 6.0),
                    (Expr::new(ExprKind::Mul(a.clone(), b.clone())), 4.0),
                ] {
                    for problem in [
                        Problem::minimize(sum(&expr)).subject_to([x.eq(1.0)]),
                        Problem::maximize(sum(&expr)).subject_to([x.eq(1.0)]),
                    ] {
                        let solution = problem.solve().unwrap();
                        assert_eq!(solution.status, SolveStatus::Optimal);
                        assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
                    }
                }
            }
        }
    }

    #[test]
    fn direct_extrema_objectives_broadcast_in_both_operand_orders() {
        let x = variable(2);
        for scalar in [
            constant(1.0),
            constant(DMatrix::from_vec(1, 1, vec![1.0])),
            constant(csc_from_triplets(1, 1, vec![0], vec![0], vec![1.0])),
        ] {
            for args in [vec![x.clone(), scalar.clone()], vec![scalar, x.clone()]] {
                for (expr, minimize, expected) in [
                    (Expr::new(ExprKind::Maximum(args.clone())), true, 4.0),
                    (Expr::new(ExprKind::Minimum(args)), false, -1.0),
                ] {
                    assert_eq!(expr.shape(), Shape::vector(2));
                    let problem = if minimize {
                        Problem::minimize(sum(&expr))
                    } else {
                        Problem::maximize(sum(&expr))
                    };
                    let solution = problem
                        .subject_to([x.eq(constant(vec![-2.0, 3.0]))])
                        .solve()
                        .unwrap();
                    assert_eq!(solution.status, SolveStatus::Optimal);
                    assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
                    assert!(matches!(
                        Problem::minimize(expr).solve(),
                        Err(CvxError::InvalidProblem(_))
                    ));
                }
            }
        }
    }

    #[test]
    fn direct_extrema_objectives_broadcast_rows_and_columns() {
        let x = variable((2, 2));
        let args = vec![
            x.clone(),
            constant(DMatrix::from_vec(1, 2, vec![1.0, 2.0])),
            constant(DMatrix::from_vec(2, 1, vec![-1.0, 2.0])),
        ];
        for (problem, expected) in [
            (
                Problem::minimize(sum(&Expr::new(ExprKind::Maximum(args.clone())))),
                10.0,
            ),
            (
                Problem::maximize(sum(&Expr::new(ExprKind::Minimum(args)))),
                -7.0,
            ),
        ] {
            let solution = problem
                .subject_to([x.eq(constant(DMatrix::from_vec(
                    2,
                    2,
                    vec![-2.0, 4.0, 3.0, -5.0],
                )))])
                .solve()
                .unwrap();
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_abs_diff_eq!(solution.value.unwrap(), expected, epsilon = 1e-7);
        }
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

    fn assert_fixed_sum(weighted: Expr, x: &Expr, target: Expr, expected: &[f64], maximize: bool) {
        assert_eq!(weighted.shape().size(), expected.len());
        let output = variable(weighted.shape());
        let problem = if maximize {
            Problem::maximize(sum(&output)).subject_to([output.le(weighted.clone())])
        } else {
            Problem::minimize(sum(&output)).subject_to([output.ge(weighted.clone())])
        };
        let solution = solve(&problem.subject_to([x.eq(target)]), expected.iter().sum());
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

    fn products_in_both_orders(weight: &Expr, expr: &Expr) -> [Expr; 4] {
        [
            weight * expr,
            expr * weight,
            Expr::new(ExprKind::Mul(weight.clone(), expr.clone())),
            Expr::new(ExprKind::Mul(expr.clone(), weight.clone())),
        ]
    }

    #[test]
    fn weighted_rows_and_columns_broadcast_in_both_operand_orders() {
        let x = variable((2, 3));
        for (weights, expected, maximize) in [
            (
                constant(DMatrix::from_vec(1, 3, vec![2.0, 0.0, 3.0])),
                [2.0, 4.0, 0.0, 0.0, 15.0, 18.0],
                false,
            ),
            (
                constant(DMatrix::from_vec(1, 3, vec![-2.0, 0.0, -3.0])),
                [-2.0, -4.0, 0.0, 0.0, -15.0, -18.0],
                true,
            ),
            (
                constant(csc_from_triplets(2, 1, vec![0], vec![0], vec![-2.0])),
                [-2.0, 0.0, -6.0, 0.0, -10.0, 0.0],
                true,
            ),
        ] {
            for weighted in products_in_both_orders(&weights, &abs(&x)) {
                assert_eq!(weighted.shape(), x.shape());
                assert_fixed_sum(
                    weighted,
                    &x,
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

        let weights = constant(DMatrix::from_vec(1, 3, vec![1.0, 0.0, 2.0])) + ones((1, 3));
        assert_fixed_sum(
            weights * abs(&x),
            &x,
            constant(DMatrix::from_vec(
                2,
                3,
                vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0],
            )),
            &[2.0, 4.0, 3.0, 4.0, 15.0, 18.0],
            false,
        );
    }

    #[test]
    fn weighted_scalar_nonlinear_expressions_broadcast() {
        let x = variable(2);
        for (weights, expected) in [
            (constant(vec![2.0, 3.0]), vec![10.0, 15.0]),
            (promote(&constant(2.0), 3), vec![10.0, 10.0, 10.0]),
        ] {
            for weighted in products_in_both_orders(&weights, &norm2(&x)) {
                assert_eq!(weighted.shape(), weights.shape());
                assert_fixed_sum(weighted, &x, constant(vec![3.0, 4.0]), &expected, false);
            }
        }
    }

    #[test]
    fn weighted_nonlinear_constants_preserve_constraint_values() -> Result<()> {
        for (expression, expected, maximize_positive) in [
            (abs(&constant(vec![-1.0, 2.0])), 8.0, false),
            (
                abs(&constant(DMatrix::from_vec(1, 2, vec![-1.0, 2.0]))),
                15.0,
                false,
            ),
            (log(&constant(vec![1.0, std::f64::consts::E])), 3.0, true),
            (norm2(&constant(vec![3.0, 4.0])), 25.0, false),
        ] {
            for sign in [1.0, -1.0] {
                let weights = constant(DMatrix::from_vec(2, 1, vec![2.0 * sign, 3.0 * sign]));
                for weighted in products_in_both_orders(&weights, &expression) {
                    let bound = sum(&weighted);
                    let z = variable(());
                    let maximize = maximize_positive != (sign < 0.0);
                    let problem = if maximize {
                        Problem::maximize(z.clone()).subject_to([z.le(bound.clone())])
                    } else {
                        Problem::minimize(z.clone()).subject_to([z.ge(bound.clone())])
                    };
                    let solution = solve(&problem, expected * sign);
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
        }
        Ok(())
    }

    #[test]
    fn weighted_matmul_coefficients_preserve_vector_products() {
        let a = reshape(&constant(vec![1.0, 2.0]), 2);
        let x = variable(3);
        let target = constant(vec![-1.0, 2.0, -3.0]);
        for (weights, expected) in [
            (
                matmul(&a, &reshape(&constant(vec![3.0, 4.0]), 2)),
                [11.0, 22.0, 33.0],
            ),
            (
                matmul(
                    &a,
                    &constant(DMatrix::from_vec(2, 3, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0])),
                ),
                [11.0, 34.0, 69.0],
            ),
        ] {
            for weighted in products_in_both_orders(&weights, &abs(&x)) {
                assert_fixed_sum(weighted, &x, target.clone(), &expected, false);
            }
        }
    }
}
