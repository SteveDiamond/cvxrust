/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Numerical checks for the models used in the runnable examples.

use approx::assert_abs_diff_eq;
use cvxrust::prelude::*;

#[path = "../examples/basic_lp.rs"]
mod basic_lp;
#[path = "../examples/lasso.rs"]
mod lasso;
#[path = "../examples/least_squares.rs"]
mod least_squares;
#[path = "../examples/portfolio.rs"]
mod portfolio;

#[test]
fn linear_program_maximizes_profit() -> Result<()> {
    let (profit, quantities) = basic_lp::solve()?;
    assert_abs_diff_eq!(profit, 176.0, epsilon = 1e-4);
    for (i, expected) in [0.0, 28.0, 24.0].into_iter().enumerate() {
        assert_abs_diff_eq!(quantities[(i, 0)], expected, epsilon = 1e-4);
    }
    Ok(())
}

#[test]
fn fitted_line_already_satisfies_nonnegativity() -> Result<()> {
    for nonnegative in [false, true] {
        let (coefficients, fitted) = least_squares::fit(nonnegative)?;
        assert_abs_diff_eq!(coefficients[(0, 0)], 1.17, epsilon = 1e-5);
        assert_abs_diff_eq!(coefficients[(1, 0)], 1.95, epsilon = 1e-5);
        for i in 0..5 {
            let expected = 1.17 + 1.95 * (i + 1) as f64;
            assert_abs_diff_eq!(fitted[(i, 0)], expected, epsilon = 1e-5);
        }
    }
    Ok(())
}

#[test]
fn lasso_recovers_the_three_active_features() -> Result<()> {
    for lambda in [0.5, 1.0] {
        let coefficients = lasso::fit(lambda)?;
        assert_eq!(coefficients.size(), 10);
        for feature in 1..=10 {
            let value = coefficients[(feature - 1, 0)];
            assert!(value.is_finite());
            assert_eq!(
                value.abs() > 0.1,
                matches!(feature, 1 | 4 | 8),
                "lambda = {lambda}, feature {feature}"
            );
        }
    }
    Ok(())
}

#[test]
fn portfolio_meets_each_return_target() -> Result<()> {
    for target in [0.09, 0.06, 0.08, 0.10, 0.12] {
        let portfolio = portfolio::optimize(target)?;
        assert!(
            portfolio.expected_return >= target - 1e-6,
            "target = {target}"
        );
        assert!(portfolio.variance > 0.0);
        assert!(portfolio.return_dual.is_finite());
        let mut total = 0.0;
        for i in 0..4 {
            let weight = portfolio.weights[(i, 0)];
            assert!(weight >= -1e-6);
            total += weight;
        }
        assert_abs_diff_eq!(total, 1.0, epsilon = 1e-6);
    }
    Ok(())
}
