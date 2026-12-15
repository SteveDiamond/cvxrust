/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! LASSO (L1-Regularized Regression) Example
//!
//! This example demonstrates L1-regularized least squares:
//!
//! ```text
//! minimize    ||A x - b||_2^2 + lambda * ||x||_1
//! ```
//!
//! L1 regularization encourages sparse solutions.

use cvxrust::prelude::*;

pub fn fit(lambda: f64) -> Result<Array> {
    // Each line contains one feature column across the six samples.
    #[rustfmt::skip]
    let a = constant_matrix(vec![
        1.0, 0.8, 0.6, 0.9, 0.7, 0.5,
        0.5, 0.3, 0.4, 0.2, 0.6, 0.1,
        0.2, 0.1, 0.3, 0.4, 0.2, 0.5,
        0.8, 0.9, 0.7, 0.6, 0.5, 0.4,
        0.1, 0.2, 0.3, 0.1, 0.4, 0.2,
        0.3, 0.4, 0.2, 0.5, 0.1, 0.6,
        0.4, 0.3, 0.5, 0.2, 0.6, 0.1,
        0.6, 0.7, 0.5, 0.8, 0.4, 0.9,
        0.2, 0.1, 0.3, 0.4, 0.2, 0.1,
        0.1, 0.2, 0.3, 0.1, 0.4, 0.2,
    ], 6, 10);

    // Generate the observations from three nonzero coefficients.
    let x_true = constant_vec(vec![3.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let b = matmul(&a, &x_true);

    let x = variable(10);
    let residual = matmul(&a, &x) - &b;
    let loss = sum_squares(&residual);
    let penalty = norm1(&x);

    // With no regularization, solve ordinary least squares.
    let objective = if lambda == 0.0 {
        loss.clone()
    } else {
        &loss + lambda * &penalty
    };
    let solution = Problem::minimize(objective).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let value = solution.value.unwrap();
    assert!(value.is_finite());

    // Evaluate the two terms at the same solution.
    let squared_error = loss.value(&solution)?.as_scalar()?;
    let l1_norm = penalty.value(&solution)?.as_scalar()?;
    println!("  Objective: {value:.6}");
    println!("  Squared error: {squared_error:.6}");
    println!("  L1 norm: {l1_norm:.6}");
    x.value(&solution)
}

#[cfg(not(test))]
fn main() -> Result<()> {
    println!("Recover sparse coefficients from 6 samples and 10 features");
    println!("True model: y = 3*x1 + 2*x4 + x8");

    // Compare ordinary least squares with two levels of L1 regularization.
    for lambda in [0.0, 0.5, 1.0] {
        println!("\nlambda = {lambda}");
        let coefficients = fit(lambda)?;
        for i in 0..coefficients.size() {
            println!("  x{}: {:.6}", i + 1, coefficients[(i, 0)]);
        }
    }
    Ok(())
}
