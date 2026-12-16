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
use nalgebra::DMatrix;

pub struct Portfolio {
    pub target_return: f64,
    pub weights: Array,
    pub expected_return: f64,
    pub variance: f64,
    pub return_dual: f64,
}

fn optimize(target_return: f64) -> Result<Portfolio> {
    // 4 assets with different risk/return profiles
    let mu = constant(vec![0.12, 0.10, 0.07, 0.05]);

    // Covariance matrix (risk)
    #[rustfmt::skip]
    let sigma = constant(DMatrix::from_vec(4, 4, vec![
        0.04,  0.01,  0.00, -0.01,
        0.01,  0.03,  0.00,  0.00,
        0.00,  0.00,  0.02,  0.00,
        -0.01,  0.00,  0.00,  0.01,
    ]));

    let x = variable(4);
    let risk = quad_form(&x, &sigma);
    let expected_return = dot(&mu, &x);
    let return_constraint = constraint!(expected_return >= target_return);
    let solution = Problem::minimize(risk)
        .subject_to([
            return_constraint.clone(),
            constraint!((sum(&x)) == 1.0),
            constraint!(x >= 0.0),
        ])
        .solve()?;

    assert_eq!(solution.status, SolveStatus::Optimal);
    let variance = solution.value.unwrap();
    assert!(variance.is_finite() && variance > 0.0);
    let expected_return = expected_return.value(&solution)?.as_scalar()?;
    assert!(expected_return.is_finite());
    let return_dual = return_constraint.dual_value(&solution)?.as_scalar()?;

    Ok(Portfolio {
        target_return,
        weights: x.value(&solution)?,
        expected_return,
        variance,
        return_dual,
    })
}

pub fn portfolios() -> Result<(Portfolio, Vec<Portfolio>)> {
    let portfolio = optimize(0.09)?;
    let mut frontier = Vec::new();
    for target in [0.06, 0.08, 0.10, 0.12] {
        frontier.push(optimize(target)?);
    }
    Ok((portfolio, frontier))
}

#[cfg(not(test))]
fn main() -> Result<()> {
    let (portfolio, frontier) = portfolios()?;
    println!("Assets: A, B, C, D");
    println!("Expected returns: [12%, 10%, 7%, 5%]");
    println!("Target return: {:.0}%\n", portfolio.target_return * 100.0);

    println!("Optimal Portfolio:");
    for (i, asset) in ["A", "B", "C", "D"].iter().enumerate() {
        println!("  Asset {asset}: {:.2}%", portfolio.weights[(i, 0)] * 100.0);
    }

    let std_dev = portfolio.variance.sqrt();
    println!(
        "  Expected return: {:.2}%",
        portfolio.expected_return * 100.0
    );
    println!("  Risk (std dev): {:.2}%", std_dev * 100.0);
    println!("  Sharpe ratio: {:.4}", portfolio.expected_return / std_dev);

    // The dual gives the marginal cost of increasing the return target.
    println!("  Return constraint dual: {:.4}", portfolio.return_dual);
    println!(
        "  Estimated variance increase per percentage point: {:.4}",
        portfolio.return_dual * 0.01
    );

    println!("\nEfficient Frontier:");
    for point in frontier {
        println!(
            "  Target: {:.1}%  Return: {:.2}%  Risk: {:.2}%",
            point.target_return * 100.0,
            point.expected_return * 100.0,
            point.variance.sqrt() * 100.0
        );
    }
    Ok(())
}
