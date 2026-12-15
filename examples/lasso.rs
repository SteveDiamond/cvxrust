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

fn main() -> Result<()> {
    println!("=== LASSO Regression ===\n");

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

    println!("Problem: Recover sparse coefficients (6 samples, 10 features)");
    println!("True model: y = 3*x1 + 2*x4 + 1*x8\n");

    // Standard least squares
    println!("--- Least Squares (lambda = 0) ---\n");

    let x_ls = variable(10);
    let residual_ls = matmul(&a, &x_ls) - &b;

    let solution_ls = Problem::minimize(sum_squares(&residual_ls)).solve()?;
    assert_eq!(solution_ls.status, SolveStatus::Optimal);
    let value = solution_ls.value.unwrap();
    assert!(value.is_finite());

    let x_ls_vals = x_ls.value(&solution_ls)?;
    println!("Coefficients:");
    for i in 0..10 {
        println!("  x{}: {:.6}", i + 1, x_ls_vals[(i, 0)]);
    }
    println!("  Objective: {:.6}", value);

    // LASSO with moderate regularization
    println!("\n--- LASSO (lambda = 0.5) ---\n");

    let lambda = 0.5;
    let x = variable(10);
    let residual = matmul(&a, &x) - &b;
    let loss = sum_squares(&residual);
    let penalty = norm1(&x);
    let objective = &loss + lambda * &penalty;

    let solution = Problem::minimize(objective).solve()?;
    assert_eq!(solution.status, SolveStatus::Optimal);
    let value = solution.value.unwrap();
    assert!(value.is_finite());

    let x_vals = x.value(&solution)?;
    let truth = x_true.value(&solution)?;
    report_sparse_coefficients(&x_vals, &truth);
    println!("  Objective: {:.6}", value);

    // Evaluate the two terms in the objective.
    let fit_err = loss.value(&solution)?.as_scalar()?;
    let l1_pen = penalty.value(&solution)?.as_scalar()?;
    println!("  Squared error: {:.6}", fit_err);
    println!("  L1 norm: {:.6}", l1_pen);

    // LASSO with strong regularization
    println!("\n--- LASSO (lambda = 1.0) ---\n");

    let lambda2 = 1.0;
    let x2 = variable(10);
    let residual2 = matmul(&a, &x2) - &b;
    let objective2 = sum_squares(&residual2) + constant(lambda2) * norm1(&x2);

    let solution2 = Problem::minimize(objective2).solve()?;
    assert_eq!(solution2.status, SolveStatus::Optimal);
    let value = solution2.value.unwrap();
    assert!(value.is_finite());

    let x2_vals = x2.value(&solution2)?;
    report_sparse_coefficients(&x2_vals, &truth);
    println!("  Objective: {:.6}", value);
    println!("\nConclusion: LASSO identifies the sparse structure!");
    Ok(())
}

fn report_sparse_coefficients(coefficients: &Array, truth: &Array) {
    println!("Coefficients:");
    for i in 0..truth.size() {
        let val = coefficients[(i, 0)];
        assert!(val.is_finite());
        let active = val.abs() > 0.1;
        assert_eq!(active, truth[(i, 0)].abs() > 0.1, "feature {}", i + 1);
        let marker = if active { " <--" } else { "" };
        println!("  x{}: {:.6}{}", i + 1, val, marker);
    }
}
