/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use super::{TOL, assert_infeasible, solve};
use crate::prelude::*;

#[test]
fn sign_attribute_shared_aliases_and_repeated_solve() -> Result<()> {
    for reverse in [false, true] {
        let raw = variable(());
        let signed = raw.with_variable_data(|v| v.nonneg = true);
        assert_eq!(raw.id(), signed.id());
        let (lhs, rhs) = if reverse {
            (&signed, &raw)
        } else {
            (&raw, &signed)
        };
        let problem = Problem::minimize(lhs + rhs).subject_to([
            raw.ge(-1.0),
            signed.le(1.0),
            signed.ge(-1.0),
            raw.le(1.0),
        ]);
        for _ in 0..2 {
            let solution = solve(&problem, 0.0);
            for alias in [&raw, &signed] {
                assert!(alias.value(&solution)?.as_scalar()?.abs() < TOL);
            }
        }
    }
    Ok(())
}

#[test]
fn sign_attribute_opposite_aliases_across_objective_and_constraints() -> Result<()> {
    let raw = variable(());
    let positive = raw.with_variable_data(|v| v.nonneg = true);
    let negative = raw.with_variable_data(|v| v.nonpos = true);
    for (objective, constrained) in [(&positive, &negative), (&negative, &positive)] {
        for problem in [
            Problem::minimize(objective.clone()),
            Problem::maximize(objective.clone()),
        ] {
            let problem = problem.subject_to([constrained.ge(-1.0), constrained.le(1.0)]);
            let solution = solve(&problem, 0.0);
            for alias in [&raw, &positive, &negative] {
                assert!(alias.value(&solution)?.as_scalar()?.abs() < TOL);
            }
        }
    }
    Ok(())
}

#[test]
fn sign_attribute_unused_clone_does_not_constrain_problem() -> Result<()> {
    for nonnegative in [true, false] {
        let raw = variable(());
        let _unused = if nonnegative {
            raw.with_variable_data(|v| v.nonneg = true)
        } else {
            raw.with_variable_data(|v| v.nonpos = true)
        };
        let problem = if nonnegative {
            Problem::minimize(raw.clone())
        } else {
            Problem::maximize(raw.clone())
        };
        let problem = problem.subject_to([raw.ge(-1.0), raw.le(1.0)]);
        let expected = if nonnegative { -1.0 } else { 1.0 };
        let solution = solve(&problem, expected);
        assert!((raw.value(&solution)?.as_scalar()? - expected).abs() < TOL);
    }
    Ok(())
}

#[test]
fn constant_products_retain_signed_variable_dependencies() {
    let x = variable(());
    let zero = 0.0 * x.with_variable_data(|v| v.nonneg = true);
    let nonlinear_constant = abs(&constant(2.0));
    let product = &zero * &nonlinear_constant;
    let matrix_product = matmul(
        &promote(&zero, (1, 1)),
        &promote(&nonlinear_constant, (1, 1)),
    );
    for expression in [
        product.clone(),
        matrix_product.clone(),
        power(&product, 0.0),
        power(&matrix_product, 0.0),
    ] {
        assert_infeasible(Problem::minimize(sum(&expression)).subject_to([x.eq(-1.0)]));
    }
}

#[test]
fn weighted_constant_coefficients_retain_variable_bounds() {
    let x = variable(2);
    let signed = x.with_variable_data(|v| v.nonneg = true);
    for weights in [0.0 * &signed, 0.0 * &signed + ones(2)] {
        assert_eq!(weights.curvature(), Curvature::Constant);
        let problem = Problem::minimize(sum(&(weights * abs(&x))))
            .subject_to([x.eq(constant(vec![-1.0, 1.0]))]);
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
        assert!(solution.primal.is_none());
    }
}

#[test]
fn empty_slices_retain_operand_sign_bounds() {
    for nonnegative in [true, false] {
        let raw = variable(3);
        let (signed, forbidden) = if nonnegative {
            (raw.with_variable_data(|v| v.nonneg = true), -1.0)
        } else {
            (raw.with_variable_data(|v| v.nonpos = true), 1.0)
        };
        let solution = Problem::minimize(sum(&slice(&signed, 1, 1)))
            .subject_to([raw.eq(forbidden)])
            .solve()
            .unwrap();
        assert_eq!(solution.status, SolveStatus::Infeasible);
    }
}

#[test]
fn zeroth_power_retains_signed_variable_dependency() {
    let x = variable(());
    let expression = power(&x.with_variable_data(|v| v.nonneg = true), 0.0);
    assert_infeasible(Problem::minimize(expression).subject_to([x.eq(-1.0)]));
}
