/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Portfolio Optimization Example
//!
//! This example demonstrates Markowitz portfolio optimization:
//!
//! ```text
//! minimize    x^T Sigma x         (minimize risk)
//! subject to  mu^T x >= target    (minimum return)
//!             sum(x) = 1          (fully invested)
//!             x >= 0              (long-only)
//! ```

use cvxrust::prelude::*;

fn main() -> Result<()> {
    println!("=== Portfolio Optimization ===\n");

    // 4 assets with different risk/return profiles
    let mu = constant_vec(vec![0.12, 0.10, 0.07, 0.05]);

    // Covariance matrix (risk)
    #[rustfmt::skip]
    let sigma = constant_matrix(vec![
        0.04,  0.01,  0.00, -0.01,
        0.01,  0.03,  0.00,  0.00,
        0.00,  0.00,  0.02,  0.00,
        -0.01,  0.00,  0.00,  0.01,
    ], 4, 4);

    println!("Assets: A, B, C, D");
    println!("Expected returns: [12%, 10%, 7%, 5%]");
    println!("Target return: 9%\n");

    // Portfolio weights
    let x = variable(4);

    // Objective: minimize portfolio variance
    let risk = quad_form(&x, &sigma);

    // Solve
    let target_return = 0.09;
    let solution = Problem::minimize(risk)
        .subject_to([
            constraint!((dot(&mu, &x)) >= target_return),
            constraint!((sum(&x)) == 1.0),
            constraint!(x >= 0.0),
        ])
        .solve()?;

    // Results
    assert_eq!(solution.status, SolveStatus::Optimal);
    let variance = solution.value.unwrap();
    assert!(variance.is_finite() && variance > 0.0);
    println!("Optimal Portfolio:");
    let portfolio = x.value(&solution)?;
    let assets = ["A", "B", "C", "D"];

    for i in 0..4 {
        println!("  Asset {}: {:.2}%", assets[i], portfolio[(i, 0)] * 100.0);
    }

    // Evaluate the return at the optimal portfolio.
    let actual_return = dot(&mu, &x).value(&solution)?.as_scalar()?;
    println!(
        "  Actual return (expression eval): {:.2}%",
        actual_return * 100.0
    );

    let std_dev = variance.sqrt();
    println!("\nPortfolio Statistics:");
    println!("  Expected return: 9.00%");
    println!("  Risk (std dev): {:.2}%", std_dev * 100.0);
    println!("  Sharpe ratio: {:.4}", 0.09 / std_dev);

    // Dual variables (shadow prices)
    println!("\nDual Variables (Shadow Prices):");
    let dual_return = solution
        .constraint_dual(0)
        .expect("missing return constraint dual");
    // The dual gives the marginal cost of increasing the return target.
    println!("  Return constraint dual: {:.4}", dual_return);
    println!("  Interpretation: Increasing target return by 1% would");
    println!(
        "  increase portfolio variance by ~{:.4}",
        dual_return.abs() * 0.01
    );

    // Efficient frontier
    println!("\n--- Efficient Frontier ---\n");

    for &target in &[0.06, 0.08, 0.10, 0.12] {
        let y = variable(4);
        let risk_y = quad_form(&y, &sigma);
        let expected_return = dot(&mu, &y);

        let sol = Problem::minimize(risk_y)
            .subject_to([
                constraint!(expected_return >= target),
                constraint!((sum(&y)) == 1.0),
                constraint!(y >= 0.0),
            ])
            .solve()?;
        assert_eq!(sol.status, SolveStatus::Optimal, "target return {target}");
        let variance = sol.value.unwrap();
        assert!(variance.is_finite() && variance >= 0.0);
        let achieved = expected_return.value(&sol)?.as_scalar()?;
        assert!(achieved.is_finite());
        let std = variance.sqrt();
        println!(
            "  Target: {:.1}%  Return: {:.2}%  Risk: {:.2}%",
            target * 100.0,
            achieved * 100.0,
            std * 100.0
        );
    }

    println!("\nHigher returns require accepting higher risk!");
    Ok(())
}
