/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::{assert_infeasible, blocks::representations, solve};
use crate::canon::{ConeConstraint, LinExpr, VariableDomains, canonicalize};
use crate::dcp::PsdStatus;
use crate::prelude::*;
use approx::assert_abs_diff_eq;
use nalgebra::{DMatrix, DVector};

fn diagonal(values: &[f64]) -> DMatrix<f64> {
    DMatrix::from_diagonal(&DVector::from_column_slice(values))
}

#[test]
fn singular_gram_forms_survive_permutations() -> Result<()> {
    let a = DMatrix::from_row_slice(2, 3, &[5.0, 0.0, 9.0, 4.0, 1.0, -10.0]);
    let matrix = a.transpose() * a;
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let permuted = DMatrix::from_fn(3, 3, |i, j| matrix[(order[i], order[j])]);
        for sign in [1.0, -1.0] {
            for p in representations(&permuted * sign) {
                let array = p.constant_value().unwrap();
                assert_eq!(array.is_psd(), Some(sign > 0.0), "order={order:?}");
                assert_eq!(
                    PsdStatus::of_array(array),
                    if sign > 0.0 {
                        PsdStatus::Psd
                    } else {
                        PsdStatus::Nsd
                    }
                );
                let x = variable(3);
                let q = quad_form(&x, &p);
                let native = if sign > 0.0 {
                    Problem::minimize(q)
                } else {
                    Problem::maximize(q)
                };
                solve(&native.subject_to([x.eq(1.0)]), sign * 221.0);

                let t = variable(());
                let z = promote(&t, 3);
                let q = quad_form(&z, &p);
                let bound = if sign > 0.0 {
                    q.le(221.0)
                } else {
                    q.ge(-221.0)
                };
                let solution = solve(&Problem::maximize(t.clone()).subject_to([bound]), 1.0);
                assert_abs_diff_eq!(t.value(&solution)?.as_scalar()?, 1.0, epsilon = 1e-5);
            }
        }
    }
    Ok(())
}

#[test]
fn zero_forms_preserve_domains_and_duals() -> Result<()> {
    let mut zero_matrices = vec![constant(0.0)];
    for n in [1, 2] {
        zero_matrices.extend(representations(DMatrix::zeros(n, n)));
    }
    for p in zero_matrices {
        let x = variable(p.shape().rows());
        let q = quad_form(&x.with_variable_data(|v| v.nonneg = true), &p);
        assert_eq!(q.curvature(), Curvature::Constant);
        assert_eq!(q.sign(), Sign::Zero);
        for problem in [Problem::minimize(q.clone()), Problem::maximize(q.clone())] {
            solve(&problem.subject_to([sum(&x).eq(2.0)]), 0.0);
        }

        let problem = Problem::minimize(&q + sum(&x)).subject_to([
            q.eq(0.0),
            sum(&x).ge(2.0),
            sum(&x).le(3.0),
        ]);
        let solution = solve(&problem, 2.0);
        assert_eq!(problem.constraints().len(), 3);
        let constraints = problem.constraints();
        assert!(
            constraints[0]
                .dual_value(&solution)?
                .as_scalar()?
                .is_finite()
        );
        assert_abs_diff_eq!(
            constraints[1].dual_value(&solution)?.as_scalar()?,
            1.0,
            epsilon = 1e-5
        );
        assert_abs_diff_eq!(
            constraints[2].dual_value(&solution)?.as_scalar()?,
            0.0,
            epsilon = 1e-5
        );
        assert!(problem.compile()?.constraint_rows(3).is_none());

        let infeasible = Problem::minimize(q).subject_to([x.eq(-1.0)]);
        assert_infeasible(infeasible);
        assert!(!Problem::minimize(quad_form(&abs(&x), &p)).is_dcp());
    }
    Ok(())
}

#[test]
fn zero_forms_in_products_preserve_variable_domains() {
    let x = variable(());
    let q = quad_form(&x.with_variable_data(|v| v.nonneg = true), &constant(0.0));
    let y = variable(2);
    let matrix = variable((2, 2));
    let zero_matrix = promote(&q, (2, 2));
    for (product, expected) in [
        (&q * &y, 0.0),
        (&y * &q, 0.0),
        ((&q + constant(2.0)) * &y, 4.0),
        (&y * (&q + constant(2.0)), 4.0),
        (matmul(&zero_matrix, &matrix), 0.0),
        (matmul(&matrix, &zero_matrix), 0.0),
    ] {
        solve(
            &Problem::minimize(sum(&product)).subject_to([y.eq(1.0), matrix.eq(1.0), x.eq(1.0)]),
            expected,
        );
        let infeasible =
            Problem::minimize(sum(&product)).subject_to([y.eq(1.0), matrix.eq(1.0), x.le(-1.0)]);
        assert_infeasible(infeasible);
    }
}

#[test]
fn constant_products_preserve_shapes_and_domains() {
    let x = variable(());
    let nonnegative = x.with_variable_data(|v| v.nonneg = true);
    for zero in [0.0 * &nonnegative, quad_form(&nonnegative, &constant(0.0))] {
        for (left_shape, right_shape, expected) in [
            (Shape::vector(2), Shape::matrix(2, 1), 5.0),
            (Shape::matrix(2, 1), Shape::vector(2), 5.0),
            (Shape::vector(2), Shape::vector(2), 5.0),
            (Shape::matrix(2, 1), Shape::matrix(2, 1), 5.0),
            (Shape::matrix(1, 2), Shape::matrix(1, 2), 5.0),
            (Shape::scalar(), Shape::scalar(), 2.0),
        ] {
            let a = promote(&zero, left_shape) + constant(1.0);
            let b = if right_shape.is_scalar() {
                &zero + constant(2.0)
            } else {
                reshape(&constant(vec![2.0, 3.0]), right_shape)
            };
            for product in [&a * &b, &b * &a] {
                let objective = if product.shape().is_vector() {
                    sum(&diag(&product))
                } else {
                    sum(&product)
                };
                solve(
                    &Problem::minimize(objective.clone()).subject_to([x.eq(1.0)]),
                    expected,
                );
                let canonical = canonicalize(&product, false, &mut VariableDomains::default());
                assert_eq!(canonical.expr.as_linear().shape, product.shape());
                let infeasible = Problem::minimize(objective).subject_to([x.le(-1.0)]);
                assert_infeasible(infeasible);
            }
        }
    }
}

#[test]
fn linear_products_preserve_vector_shape() {
    let x = variable((2, 1));
    let coefficients = reshape(&constant(vec![2.0, 3.0]), 2);
    let scalar = promote(&constant(2.0), 2);
    let column = constant(DMatrix::from_vec(2, 1, vec![2.0, 3.0]));
    for (product, expected) in [
        (&scalar * &column, 10.0),
        (&column * &scalar, 10.0),
        (&coefficients * &x, 5.0),
        (&x * &coefficients, 5.0),
    ] {
        assert_eq!(product.shape(), Shape::vector(2));
        solve(
            &Problem::minimize(sum(&diag(&product))).subject_to([x.eq(1.0)]),
            expected,
        );
        let canonical = canonicalize(&product, false, &mut VariableDomains::default());
        assert_eq!(canonical.expr.as_linear().shape, product.shape());
    }
}

#[test]
fn cumulative_constant_multipliers_preserve_values_and_domains() {
    let x = variable(());
    let zero = quad_form(&x.with_variable_data(|v| v.nonneg = true), &constant(0.0));
    let y = variable(2);
    let matrix = variable((2, 2));
    let coefficients = cumsum(&(&zero + constant(vec![1.0, 2.0])));
    let matrix_constant = &zero + constant(DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
    let row_sums = cumsum(&matrix_constant);
    let column_sums = cumsum_axis(&matrix_constant, 1);
    for (objective, expected) in [
        (cumsum(&(&zero + constant(2.0))) * &x, 6.0),
        (sum(&(&coefficients * &y)), 4.0),
        (sum(&(&y * &coefficients)), 4.0),
        (matmul(&transpose(&coefficients), &y), 4.0),
        (matmul(&transpose(&y), &coefficients), 4.0),
        (sum(&(cumsum(&coefficients) * &y)), 5.0),
        (sum(&(&row_sums * &matrix)), 14.0),
        (sum(&matmul(&row_sums, &y)), 14.0),
        (sum(&(&column_sums * &matrix)), 13.0),
    ] {
        solve(
            &Problem::minimize(objective.clone()).subject_to([
                x.eq(3.0),
                y.eq(1.0),
                matrix.eq(1.0),
            ]),
            expected,
        );
        let infeasible =
            Problem::minimize(objective).subject_to([x.le(-1.0), y.eq(1.0), matrix.eq(1.0)]);
        assert_infeasible(infeasible);
    }
}

#[test]
fn roundoff_projection_agrees_in_native_and_cone_forms() -> Result<()> {
    for sign in [1.0, -1.0] {
        for p in representations(diagonal(&[sign, -sign * 1e-15])) {
            let z = constant(vec![0.0, 1e8]);
            let q = 100.0 * quad_form(&z, &p);
            let native = if sign > 0.0 {
                Problem::minimize(q.clone())
            } else {
                Problem::maximize(q.clone())
            };
            let cone = if sign > 0.0 {
                Problem::minimize(maximum([q.clone(), constant(-1.0)]))
            } else {
                Problem::maximize(minimum([q.clone(), constant(1.0)]))
            };
            for (problem, expected) in [(native, -sign * 1000.0), (cone, -sign)] {
                let mut canonical = canonicalize(
                    &(sign * problem.objective().expr()),
                    true,
                    &mut VariableDomains::default(),
                );
                // A fixed scalar also permits solving the constant native objective.
                let fixed = variable(());
                let id = fixed.id();
                canonical.aux_vars.push((id, fixed.shape()));
                canonical.constraints.push(ConeConstraint::Zero {
                    a: LinExpr::variable(id, fixed.shape()),
                });
                let stuffed = crate::solver::stuff_problem(
                    &canonical.expr.into_quadratic(),
                    &canonical.constraints,
                    &canonical.aux_vars,
                );
                let projected = crate::solver::solve(&stuffed, &Settings::default())?;
                assert_eq!(projected.status, SolveStatus::Optimal);
                let canonical_value = sign * projected.value.unwrap();
                assert_abs_diff_eq!(canonical_value, 0.0, epsilon = 1e-5);

                let solution = solve(&problem, expected);
                let evaluated = q.value(&solution)?.as_scalar()?;
                assert_abs_diff_eq!(evaluated, -sign * 1000.0, epsilon = 1e-8);
                let error_bound = 16.0 * 2.0 * f64::EPSILON * 100.0 * 1e16;
                assert!((canonical_value - evaluated).abs() <= error_bound);
            }
        }
    }
    Ok(())
}
