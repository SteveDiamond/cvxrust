/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Basic Linear Programming Example
//!
//! This example demonstrates solving a simple linear program:
//!
//! ```text
//! maximize    c^T x
//! subject to  A x <= b, x >= 0
//! ```

use cvxrust::prelude::*;

fn main() -> Result<()> {
    println!("=== Basic Linear Program ===\n");

    // Problem: Maximize profit = 3*x_1 + 2*x_2 + 5*x_3
    // subject to:
    //   2*x_1 + x_2 + 3*x_3 <= 100  (resource constraint 1)
    //   x_1 + 2*x_2 + x_3 <= 80     (resource constraint 2)
    //   x >= 0

    println!("Problem: Maximize 3*x1 + 2*x2 + 5*x3");
    println!("Subject to:");
    println!("  2*x1 + x2 + 3*x3 <= 100");
    println!("  x1 + 2*x2 + x3 <= 80");
    println!("  x >= 0\n");

    // Create variables
    let x = variable(3);

    // Coefficients
    let c = constant_vec(vec![3.0, 2.0, 5.0]);
    // Each column lists the two resource requirements for one product.
    let a = constant_matrix(vec![2.0, 1.0, 1.0, 2.0, 3.0, 1.0], 2, 3);
    let b = constant_vec(vec![100.0, 80.0]);

    // Objective: maximize c^T x (minimize -c^T x)
    let objective = -dot(&c, &x);

    // Solve
    println!("Solving...");
    let solution = Problem::minimize(objective)
        .subject_to([constraint!((matmul(&a, &x)) <= b), constraint!(x >= 0.0)])
        .solve()?;

    // Display results
    println!("\nResults:");
    println!("  Status: {:?}", solution.status);
    assert_eq!(solution.status, SolveStatus::Optimal);
    let profit = -solution.value.unwrap();
    assert!((profit - 176.0).abs() < 1e-4);
    println!("  Optimal profit: {profit:.4}");

    // At the optimum, products 2 and 3 use up both resources.
    let x_vals = x.value(&solution)?;
    for (i, expected) in [0.0, 28.0, 24.0].into_iter().enumerate() {
        let quantity = x_vals[(i, 0)];
        assert!((quantity - expected).abs() < 1e-4);
        println!("  x{} = {quantity:.4}", i + 1);
    }
    Ok(())
}
