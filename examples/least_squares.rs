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

pub const OBSERVATIONS: [f64; 5] = [3.1, 5.2, 6.8, 9.1, 10.9];

pub fn fit(observations: [f64; 5], nonnegative: bool) -> Result<(Array, Array)> {
    // Each row of A is [1, x_i] for the line y = w_0 + w_1*x.
    let x = constant_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let a = hstack(vec![ones(5), x]);
    let b = constant_vec(observations.to_vec());

    let w = variable(2);
    let fitted = matmul(&a, &w);
    let residual = &fitted - &b;
    let mut problem = Problem::minimize(sum_squares(&residual));
    if nonnegative {
        problem = problem.constraint(constraint!(w >= 0.0));
    }

    let solution = problem.solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let objective = solution.value.unwrap();
    assert!(objective.is_finite());
    println!("  Squared error: {objective:.6}");

    Ok((w.value(&solution)?, fitted.value(&solution)?))
}

#[cfg(not(test))]
fn main() -> Result<()> {
    println!("Fitting y = w0 + w1*x to 5 data points");
    for (label, nonnegative) in [("Unconstrained", false), ("Nonnegative", true)] {
        println!("\n{label} least squares");
        let (coefficients, fitted) = fit(OBSERVATIONS, nonnegative)?;
        println!("  Intercept: {:.6}", coefficients[(0, 0)]);
        println!("  Slope: {:.6}", coefficients[(1, 0)]);
        print!("  Fitted values:");
        for i in 0..fitted.size() {
            print!(" {:.2}", fitted[(i, 0)]);
        }
        println!();
    }
    Ok(())
}
