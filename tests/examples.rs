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
        let (coefficients, fitted) = least_squares::fit(least_squares::OBSERVATIONS, nonnegative)?;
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
fn nonnegative_fit_can_bind_either_coefficient() -> Result<()> {
    // For y = 6 - x the best nondecreasing fit is the mean. For y = x - 2
    // the best nonnegative fit passes through the origin with slope x^T y / x^T x.
    for (observations, line, constrained) in [
        ([5.0, 4.0, 3.0, 2.0, 1.0], [6.0, -1.0], [3.0, 0.0]),
        ([-1.0, 0.0, 1.0, 2.0, 3.0], [-2.0, 1.0], [0.0, 5.0 / 11.0]),
    ] {
        for (nonnegative, expected) in [(false, line), (true, constrained)] {
            let (coefficients, _) = least_squares::fit(observations, nonnegative)?;
            for (i, value) in expected.into_iter().enumerate() {
                assert_abs_diff_eq!(coefficients[(i, 0)], value, epsilon = 1e-5);
            }
        }
    }
    Ok(())
}

#[test]
fn lasso_recovers_the_three_active_features() -> Result<()> {
    let fits = lasso::regularization_path()?;
    assert_eq!(fits.len(), 3);
    for (fit, lambda) in fits.into_iter().zip([0.0, 0.5, 1.0]) {
        assert_abs_diff_eq!(fit.lambda, lambda, epsilon = 1e-12);
        assert_eq!(fit.coefficients.size(), 10);
        let mut l1_norm = 0.0;
        for feature in 1..=10 {
            let value = fit.coefficients[(feature - 1, 0)];
            assert!(value.is_finite());
            l1_norm += value.abs();
            if lambda > 0.0 {
                assert_eq!(
                    value.abs() > 0.1,
                    matches!(feature, 1 | 4 | 8),
                    "lambda = {lambda}, feature {feature}"
                );
            }
        }
        if lambda == 0.0 {
            // The observations were generated without noise.
            assert_abs_diff_eq!(fit.squared_error, 0.0, epsilon = 1e-8);
        }
        assert_abs_diff_eq!(fit.l1_norm, l1_norm, epsilon = 1e-8);
        assert_abs_diff_eq!(
            fit.objective,
            fit.squared_error + lambda * l1_norm,
            epsilon = 1e-8
        );
    }
    Ok(())
}

#[test]
fn portfolio_meets_each_return_target() -> Result<()> {
    let (main, frontier) = portfolio::portfolios()?;
    assert_eq!(frontier.len(), 4);
    let portfolios = std::iter::once(main).chain(frontier);
    for (portfolio, target) in portfolios.zip([0.09, 0.06, 0.08, 0.10, 0.12]) {
        assert_abs_diff_eq!(portfolio.target_return, target, epsilon = 1e-12);
        assert!(portfolio.variance > 0.0);
        assert!(portfolio.return_dual.is_finite());
        let mut total = 0.0;
        let mut achieved = 0.0;
        for (i, rate) in [0.12, 0.10, 0.07, 0.05].into_iter().enumerate() {
            let weight = portfolio.weights[(i, 0)];
            assert!(weight >= -1e-6);
            total += weight;
            achieved += rate * weight;
        }
        assert_abs_diff_eq!(total, 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(portfolio.expected_return, achieved, epsilon = 1e-6);
        assert!(achieved >= target - 1e-6, "target = {target}");
        // A slack return constraint has zero marginal cost.
        assert_abs_diff_eq!(
            portfolio.return_dual * (achieved - target),
            0.0,
            epsilon = 1e-6
        );
    }
    Ok(())
}
