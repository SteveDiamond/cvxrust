/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Finite constant values with nonlinear domain checks.

use super::{Array, Expr};
use crate::expr::ExprKind;
use crate::expr::power::PowerKind;
use crate::expr::semidefinite::{self, Definiteness};

pub(crate) enum ConstantEvaluation {
    Value(Array),
    InvalidDomain,
}

/// Scalar reductions that can consume a sparse operand without dense storage.
pub(super) fn reduction_input(expr: &Expr) -> Option<&Expr> {
    match expr.kind() {
        ExprKind::Norm1(x)
        | ExprKind::Norm2(x)
        | ExprKind::NormInf(x)
        | ExprKind::InducedNorm(x, _)
        | ExprKind::Sum(x, None)
        | ExprKind::SumSquares(x)
        | ExprKind::QuadOverLin(x, _) => Some(x),
        _ => None,
    }
}

pub(crate) fn sparse_reduction_input(expr: &Expr) -> Option<&Array> {
    reduction_input(expr)?
        .constant_value()
        .filter(|v| matches!(v, Array::Sparse(_)))
}

/// Keep overflowing reductions scalar. Indexing may discard them before we
/// check the final conic data for nonfinite entries.
pub(crate) fn evaluate_for_canonicalization(expr: &Expr) -> Option<ConstantEvaluation> {
    fold_constant(expr, reduction_input(expr).is_some())
}

/// Return None for variable-dependent or unsupported numerical expressions.
pub(crate) fn evaluate_constant(expr: &Expr) -> Option<ConstantEvaluation> {
    fold_constant(expr, false)
}

fn fold_constant(expr: &Expr, allow_nonfinite: bool) -> Option<ConstantEvaluation> {
    use ConstantEvaluation::{InvalidDomain, Value};

    enum Step<'a> {
        Visit(&'a Expr, bool),
        Fold(&'a Expr, usize, bool),
    }
    use Step::{Fold, Visit};

    if let Some(value) = expr.constant_value() {
        return all_entries(value, f64::is_finite).then(|| Value(value.clone()));
    }

    // Skip variable-dependent trees before checking storage. Checking each
    // matrix product's shape would otherwise revisit every nested product.
    if expr.has_variables() {
        return None;
    }

    // Keep pending operations on the heap. Fold in operand order so domain
    // errors and nonfinite intermediate results retain their usual meaning.
    let mut pending = vec![Visit(expr, allow_nonfinite)];
    let mut results = Vec::new();
    while let Some(step) = pending.pop() {
        let (expr, allow_nonfinite) = match step {
            Visit(expr, allow) => (expr, allow),
            Fold(expr, start, allow) => {
                let mut operands = Vec::with_capacity(results.len() - start);
                let mut invalid = false;
                for child in results.drain(start..) {
                    match child {
                        Value(value) => operands.push(value),
                        InvalidDomain => invalid = true,
                    }
                }
                let result = fold_node(expr, operands, invalid)?;
                if !allow && matches!(&result, Value(value) if !all_entries(value, f64::is_finite))
                {
                    return None;
                }
                results.push(result);
                continue;
            }
        };
        if matches!(expr.kind(), ExprKind::Power(_, p) if PowerKind::classify(*p).is_none()) {
            return None;
        }
        expr.validate_result_storage().ok()?;
        pending.push(Fold(expr, results.len(), allow_nonfinite));

        // A reduction can consume a literal directly, including sparse data.
        // Its denominator, if any, still needs a finite value and a domain check.
        if allow_nonfinite {
            if let Some(value) = reduction_input(expr).and_then(Expr::constant_value) {
                results.push(Value(value.clone()));
                if let ExprKind::QuadOverLin(_, y) = expr.kind() {
                    pending.push(Visit(y, false));
                }
                continue;
            }
        }

        // Let indexing discard nonfinite entries through affine operations.
        // Domain violations always propagate, even from an unselected entry.
        let allow_child = match expr.kind() {
            ExprKind::Index(..) => true,
            ExprKind::Neg(_)
            | ExprKind::Add(..)
            | ExprKind::Mul(..)
            | ExprKind::MatMul(..)
            | ExprKind::Sum(..)
            | ExprKind::Cumsum(..)
            | ExprKind::Trace(_)
            | ExprKind::VStack(_)
            | ExprKind::HStack(_)
            | ExprKind::Transpose(_)
            | ExprKind::Reshape(..)
            | ExprKind::Promote(..)
            | ExprKind::Diag(_) => allow_nonfinite,
            _ => false,
        };
        expr.kind()
            .for_each_child_rev(|child| pending.push(Visit(child, allow_child)));
    }
    results.pop()
}

fn fold_node(expr: &Expr, mut values: Vec<Array>, invalid: bool) -> Option<ConstantEvaluation> {
    use ConstantEvaluation::{InvalidDomain, Value};

    let corrected_matrix = if let ExprKind::QuadForm(x, p) = expr.kind() {
        let p = p.constant_value()?;
        let analysis = semidefinite::analyze(p)?;
        let shape = x.try_shape().ok()?;
        if analysis.kind == Definiteness::Indefinite
            || shape.cols() != 1
            || shape.rows() != analysis.matrix.nrows()
        {
            return None;
        }
        Some(analysis.matrix)
    } else {
        None
    };
    if invalid {
        // A domain violation can only represent infeasibility for a well-shaped expression.
        expr.try_shape().ok()?;
        return Some(InvalidDomain);
    }
    if let Some(matrix) = corrected_matrix {
        // Use the same semidefinite correction as quadratic canonicalization.
        values[1] = Array::Dense(matrix);
    }

    let in_domain = match expr.kind() {
        ExprKind::Log(_) => all_entries(&values[0], |x| x > 0.0),
        ExprKind::Entropy(_) => all_entries(&values[0], |x| x >= 0.0),
        ExprKind::QuadOverLin(_, _) => values[1].scalar_entry()? > 0.0,
        ExprKind::Power(_, p) => {
            let kind = PowerKind::classify(*p)?;
            all_entries(&values[0], |x| kind.contains(x))
        }
        _ => true,
    };
    if !in_domain {
        return Some(InvalidDomain);
    }

    let mut values = values.into_iter();
    let value = expr
        .eval_with(|_| Ok(values.next().expect("constant operand was evaluated")))
        .ok()?;
    Some(Value(value))
}

fn all_entries(array: &Array, predicate: impl Fn(f64) -> bool) -> bool {
    match array {
        Array::Scalar(v) => predicate(*v),
        Array::Dense(m) => m.iter().all(|&v| predicate(v)),
        Array::Sparse(m) => {
            m.values().iter().all(|&v| predicate(v))
                && (predicate(0.0) || m.nrows().checked_mul(m.ncols()) == Some(m.nnz()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ConstantEvaluation, evaluate_constant};
    use crate::atoms::{
        entropy, exp, hstack, index, log, matmul, power, quad_form, quad_over_lin, reshape, select,
        slice, sum_squares,
    };
    use crate::expr::{Array, AxisIndex, Expr, VariableBuilder, constant};

    fn assert_scalar(expr: Expr, expected: f64) {
        let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&expr) else {
            panic!("expected a finite constant value");
        };
        assert!((value.as_scalar().unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn singleton_selection_folding_preserves_array_variants() {
        let vector = reshape(&constant(vec![2.0, 0.0, 5.0]), 3);
        let matrix = constant(nalgebra_sparse::CscMatrix::identity(2));
        for (expression, scalar, expected) in [
            (slice(&vector, 2, 3), false, 5.0),
            (index(&vector, 2), true, 5.0),
            (
                select(&matrix, AxisIndex::Slice(0, 1), AxisIndex::Slice(1, 2)),
                false,
                0.0,
            ),
            (
                select(&matrix, AxisIndex::Index(0), AxisIndex::Index(1)),
                true,
                0.0,
            ),
        ] {
            let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&expression) else {
                panic!("expected a finite constant selection");
            };
            if scalar {
                assert!(matches!(value, Array::Scalar(_)));
            } else {
                let Array::Dense(matrix) = &value else {
                    panic!("expected a dense singleton");
                };
                assert_eq!(matrix.shape(), (1, 1));
            }
            assert!((value[(0, 0)] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn nonlinear_constants_respect_domain_boundaries() {
        for (expression, expected) in [
            (log(&constant(std::f64::consts::E)), 1.0),
            (entropy(&constant(0.0)), 0.0),
            (
                quad_over_lin(&constant(vec![-3.0, 4.0]), &constant(5.0)),
                5.0,
            ),
            (power(&constant(-2.0), 0.0), 1.0),
            (power(&constant(-2.0), 1.0), -2.0),
            (power(&constant(-2.0), 2.0), 4.0),
            (power(&constant(-2.0), 4.0), 16.0),
            (power(&constant(-2.0), 6.0), 64.0),
            (power(&constant(0.0), 0.5), 0.0),
            (power(&constant(4.0), 0.5), 2.0),
            (power(&constant(2.0), -1.0), 0.5),
        ] {
            assert_scalar(expression, expected);
        }
        for expression in [
            log(&constant(0.0)),
            log(&constant(-1.0)),
            entropy(&constant(-1.0)),
            quad_over_lin(&constant(1.0), &constant(0.0)),
            quad_over_lin(&constant(1.0), &constant(-1.0)),
            power(&constant(-1.0), 0.5),
            power(&constant(-1.0), 1.5),
            power(&constant(-1.0), 3.0),
            power(&constant(-1.0), 1.0 - 1e-12),
            power(&constant(-1.0), 1.0 + 1e-12),
            power(&constant(-1.0), 2.0 - 1e-12),
            power(&constant(-1.0), 2.0 + 1e-12),
            power(&constant(0.0), -1.0),
            power(&constant(0.0), -1e-12),
        ] {
            assert!(matches!(
                evaluate_constant(&expression),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
    }

    #[test]
    fn sparse_implicit_zeros_participate_in_domain_checks() {
        let identity = constant(nalgebra_sparse::CscMatrix::identity(2));
        for expression in [log(&identity), power(&identity, -1.0)] {
            assert!(matches!(
                evaluate_constant(&expression),
                Some(ConstantEvaluation::InvalidDomain)
            ));
        }
        let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&entropy(&identity)) else {
            panic!("zero entropy arguments are valid");
        };
        for row in 0..2 {
            for column in 0..2 {
                assert!(value[(row, column)].abs() < 1e-12);
            }
        }
    }

    #[test]
    fn zero_results_do_not_hide_invalid_child_domains() {
        for invalid in [log(&constant(-1.0)), entropy(&constant(-1.0))] {
            for expression in [power(&invalid, 0.0), 0.0 * &invalid, &invalid * 0.0] {
                assert!(matches!(
                    evaluate_constant(&expression),
                    Some(ConstantEvaluation::InvalidDomain)
                ));
            }
        }
    }

    #[test]
    fn folding_stops_at_overflow_in_a_shared_expression() {
        // Each layer doubles the number of paths to the same constant.
        let expr = (0..35).fold(constant(2.0), |x, _| {
            sum_squares(&hstack(vec![x.clone(), x]))
        });
        assert!(!expr.has_variables());
        assert!(evaluate_constant(&expr).is_none());
        assert!(expr.is_nonneg());
    }

    #[test]
    fn variable_presence_prevents_folding_invalid_children() {
        let invalid = log(&constant(nalgebra::DMatrix::from_vec(1, 1, vec![-1.0])));
        let x = VariableBuilder::new((1, 1)).nonneg().build();
        for expression in [
            &invalid + &x,
            &x + &invalid,
            &invalid * &x,
            &x * &invalid,
            matmul(&invalid, &x),
            matmul(&x, &invalid),
        ] {
            assert!(evaluate_constant(&expression).is_none());
        }
    }

    #[test]
    fn unsupported_numerics_are_not_domain_failures() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(evaluate_constant(&constant(value)).is_none());
            assert!(evaluate_constant(&power(&constant(2.0), value)).is_none());
        }
        for expression in [
            exp(&constant(1000.0)),
            constant(f64::MAX) * constant(2.0),
            power(&exp(&constant(1000.0)), 0.0),
        ] {
            assert!(evaluate_constant(&expression).is_none());
        }
    }

    #[test]
    fn quadratic_forms_apply_supported_corrections() {
        let x = constant(vec![1.0, 2.0]);
        assert_scalar(
            quad_form(
                &x,
                &constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0])),
            ),
            5.0,
        );
        assert_scalar(
            quad_form(
                &x,
                &constant(nalgebra::DMatrix::from_vec(
                    2,
                    2,
                    vec![1.0, 0.0, 1e-12, 1.0],
                )),
            ),
            5.0 + 2e-12,
        );
        let scaled = constant(vec![1.0, 1e8]);
        for sign in [1.0, -1.0] {
            let q = quad_form(
                &scaled,
                &constant(nalgebra::DMatrix::from_vec(
                    2,
                    2,
                    vec![sign, 0.0, 0.0, -sign * 1e-16],
                )),
            );
            assert_scalar(q.clone(), sign);
            assert_scalar(&q * &q, 1.0);
        }
        for entries in [
            vec![1.0, 0.0, 0.0, -1.0],
            vec![1.0, 0.0, 0.5, 1.0],
            vec![1.0, 0.0, 0.0, f64::INFINITY],
        ] {
            let matrix = constant(nalgebra::DMatrix::from_vec(2, 2, entries));
            assert!(evaluate_constant(&quad_form(&x, &matrix)).is_none());
        }
        assert!(evaluate_constant(&quad_form(&x, &constant(1.0))).is_none());
        assert!(
            evaluate_constant(&quad_form(
                &constant(nalgebra::DMatrix::from_vec(1, 2, vec![1.0, 2.0])),
                &constant(nalgebra::DMatrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0])),
            ))
            .is_none()
        );
    }
}
