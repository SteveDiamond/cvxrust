/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Least Squares Regression Example
//!
//! This example demonstrates linear regression:
//!
//! ```text
//! minimize    ||A x - b||_2^2
//! ```

use cvxrust::prelude::*;

fn main() -> Result<()> {
    println!("=== Least Squares Regression ===\n");

    // Fit a line y = w_0 + w_1*x to data
    let x = constant_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let a = hstack(vec![ones(5), x]);
    let b = constant_vec(vec![3.1, 5.2, 6.8, 9.1, 10.9]);

    println!("Fitting y = w0 + w1*x to 5 data points\n");

    // Unconstrained least squares
    let w = variable(2);
    let residual = matmul(&a, &w) - &b;

    println!("Solving unconstrained least squares...");
    let solution = Problem::minimize(sum_squares(&residual)).solve()?;

    println!("\nUnconstrained Results:");
    println!("  Status: {:?}", solution.status);
    assert_eq!(solution.status, SolveStatus::Optimal);
    let objective = solution.value.unwrap();
    assert!(objective.is_finite());
    println!("  Optimal value: {:.6}", objective);

    let w_vals = w.value(&solution)?;
    println!("  w0 (intercept) = {:.6}", w_vals[(0, 0)]);
    println!("  w1 (slope)     = {:.6}", w_vals[(1, 0)]);

    // Evaluate the fitted values at the same solution.
    let fitted = matmul(&a, &w).value(&solution)?;
    println!(
        "  Fitted values: [{:.2}, {:.2}, {:.2}, {:.2}, {:.2}]",
        fitted[(0, 0)],
        fitted[(1, 0)],
        fitted[(2, 0)],
        fitted[(3, 0)],
        fitted[(4, 0)]
    );

    // Constrained least squares (w >= 0)
    println!("\n--- Constrained Least Squares (w >= 0) ---\n");

    let w2 = variable(2);
    let residual2 = matmul(&a, &w2) - &b;

    let solution2 = Problem::minimize(sum_squares(&residual2))
        .constraint(constraint!(w2 >= 0.0))
        .solve()?;

    println!("Constrained Results:");
    println!("  Status: {:?}", solution2.status);
    assert_eq!(solution2.status, SolveStatus::Optimal);
    let objective2 = solution2.value.unwrap();
    assert!(objective2.is_finite());
    println!("  Optimal value: {:.6}", objective2);

    let w2_vals = w2.value(&solution2)?;
    println!("  w0 (intercept) = {:.6}", w2_vals[(0, 0)]);
    println!("  w1 (slope)     = {:.6}", w2_vals[(1, 0)]);

    // The fitted line already satisfies the nonnegativity constraints.
    for coefficients in [w_vals, w2_vals] {
        assert!((coefficients[(0, 0)] - 1.17).abs() < 1e-5);
        assert!((coefficients[(1, 0)] - 1.95).abs() < 1e-5);
    }
    Ok(())
}
