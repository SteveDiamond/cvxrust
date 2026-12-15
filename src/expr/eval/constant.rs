/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Finite constant values with nonlinear domain checks.

use super::{Array, Expr};
use crate::expr::power::PowerKind;
use crate::expr::semidefinite::{self, Definiteness};

pub(crate) enum ConstantEvaluation {
    Value(Array),
    InvalidDomain,
}

/// Return None for variable-dependent or unsupported numerical expressions.
pub(crate) fn evaluate_constant(expr: &Expr) -> Option<ConstantEvaluation> {
    use ConstantEvaluation::{InvalidDomain, Value};

    if matches!(expr, Expr::Power(_, p) if PowerKind::classify(*p).is_none()) {
        return None;
    }

    let children: Vec<&Expr> = match expr {
        Expr::Variable(_) => return None,
        Expr::Constant(c) => {
            return all_entries(&c.value, f64::is_finite).then(|| Value(c.value.clone()));
        }
        Expr::Add(a, b)
        | Expr::Mul(a, b)
        | Expr::MatMul(a, b)
        | Expr::QuadForm(a, b)
        | Expr::QuadOverLin(a, b) => vec![a, b],
        Expr::Neg(a)
        | Expr::Promote(a, _)
        | Expr::Sum(a, _)
        | Expr::Reshape(a, _)
        | Expr::Index(a, _)
        | Expr::Transpose(a)
        | Expr::Trace(a)
        | Expr::Norm1(a)
        | Expr::Norm2(a)
        | Expr::NormInf(a)
        | Expr::Abs(a)
        | Expr::Pos(a)
        | Expr::NegPart(a)
        | Expr::SumSquares(a)
        | Expr::Exp(a)
        | Expr::Log(a)
        | Expr::Entropy(a)
        | Expr::Power(a, _)
        | Expr::Cumsum(a, _)
        | Expr::Diag(a) => vec![a],
        Expr::VStack(exprs) | Expr::HStack(exprs) | Expr::Maximum(exprs) | Expr::Minimum(exprs) => {
            exprs.iter().map(|e| e.as_ref()).collect()
        }
    };

    let mut values = Vec::with_capacity(children.len());
    let mut invalid = false;
    for child in children {
        // A later variable must prevent folding even after an invalid child.
        match evaluate_constant(child)? {
            Value(value) => values.push(value),
            InvalidDomain => invalid = true,
        }
    }
    fold_node(expr, values, invalid)
}

// Keep validation and arithmetic temporaries out of the recursive traversal.
fn fold_node(expr: &Expr, mut values: Vec<Array>, invalid: bool) -> Option<ConstantEvaluation> {
    use ConstantEvaluation::{InvalidDomain, Value};

    let corrected_matrix = if let Expr::QuadForm(x, p) = expr {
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
        return Some(InvalidDomain);
    }
    if let Some(matrix) = corrected_matrix {
        // Use the same semidefinite correction as quadratic canonicalization.
        values[1] = Array::Dense(matrix);
    }

    let in_domain = match expr {
        Expr::Log(_) => all_entries(&values[0], |x| x > 0.0),
        Expr::Entropy(_) => all_entries(&values[0], |x| x >= 0.0),
        Expr::QuadOverLin(_, _) => values[1].scalar_entry()? > 0.0,
        Expr::Power(_, p) => {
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
    all_entries(&value, f64::is_finite).then_some(Value(value))
}

fn all_entries(array: &Array, predicate: impl Fn(f64) -> bool) -> bool {
    match array {
        Array::Scalar(v) => predicate(*v),
        Array::Dense(m) => m.iter().all(|&v| predicate(v)),
        Array::Sparse(m) => {
            m.values().iter().all(|&v| predicate(v))
                && (m.nnz() == m.nrows() * m.ncols() || predicate(0.0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ConstantEvaluation, evaluate_constant};
    use crate::atoms::{
        entropy, exp, index, log, matmul, power, quad_form, quad_over_lin, reshape, select, slice,
    };
    use crate::expr::{
        Array, AxisIndex, Expr, VariableExt, constant, constant_matrix, constant_sparse,
        constant_vec, variable,
    };

    fn assert_scalar(expr: Expr, expected: f64) {
        let Some(ConstantEvaluation::Value(value)) = evaluate_constant(&expr) else {
            panic!("expected a finite constant value");
        };
        assert!((value.as_scalar().unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn singleton_selection_folding_preserves_array_variants() {
        let vector = reshape(&constant_vec(vec![2.0, 0.0, 5.0]), 3);
        let matrix = constant_sparse(nalgebra_sparse::CscMatrix::identity(2));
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
                quad_over_lin(&constant_vec(vec![-3.0, 4.0]), &constant(5.0)),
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
        let identity = constant_sparse(nalgebra_sparse::CscMatrix::identity(2));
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
    fn variable_presence_prevents_folding_invalid_children() {
        let invalid = log(&constant_matrix(vec![-1.0], 1, 1));
        let x = variable((1, 1)).nonneg();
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
        let x = constant_vec(vec![1.0, 2.0]);
        assert_scalar(
            quad_form(&x, &constant_matrix(vec![1.0, 0.0, 0.0, 1.0], 2, 2)),
            5.0,
        );
        assert_scalar(
            quad_form(&x, &constant_matrix(vec![1.0, 0.0, 1e-12, 1.0], 2, 2)),
            5.0 + 2e-12,
        );
        let scaled = constant_vec(vec![1.0, 1e8]);
        for sign in [1.0, -1.0] {
            let q = quad_form(
                &scaled,
                &constant_matrix(vec![sign, 0.0, 0.0, -sign * 1e-16], 2, 2),
            );
            assert_scalar(q.clone(), sign);
            assert_scalar(&q * &q, 1.0);
        }
        for entries in [
            vec![1.0, 0.0, 0.0, -1.0],
            vec![1.0, 0.0, 0.5, 1.0],
            vec![1.0, 0.0, 0.0, f64::INFINITY],
        ] {
            let matrix = constant_matrix(entries, 2, 2);
            assert!(evaluate_constant(&quad_form(&x, &matrix)).is_none());
        }
        assert!(evaluate_constant(&quad_form(&x, &constant(1.0))).is_none());
        assert!(
            evaluate_constant(&quad_form(
                &constant_matrix(vec![1.0, 2.0], 1, 2),
                &constant_matrix(vec![1.0, 0.0, 0.0, 1.0], 2, 2),
            ))
            .is_none()
        );
    }
}
