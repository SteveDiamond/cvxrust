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

pub fn solve() -> Result<(f64, Array)> {
    // Problem: Maximize profit = 3*x_1 + 2*x_2 + 5*x_3
    // subject to:
    //   2*x_1 + x_2 + 3*x_3 <= 100  (resource constraint 1)
    //   x_1 + 2*x_2 + x_3 <= 80     (resource constraint 2)
    //   x >= 0

    let x = variable(3);

    let c = constant_vec(vec![3.0, 2.0, 5.0]);
    // Each column lists the two resource requirements for one product.
    let a = constant_matrix(vec![2.0, 1.0, 1.0, 2.0, 3.0, 1.0], 2, 3);
    let b = constant_vec(vec![100.0, 80.0]);

    // Objective: maximize c^T x (minimize -c^T x)
    let objective = -dot(&c, &x);

    let solution = Problem::minimize(objective)
        .subject_to([constraint!((matmul(&a, &x)) <= b), constraint!(x >= 0.0)])
        .solve()?;

    assert_eq!(solution.status, SolveStatus::Optimal);
    let profit = -solution.value.unwrap();
    assert!(profit.is_finite());
    Ok((profit, x.value(&solution)?))
}

#[cfg(not(test))]
fn main() -> Result<()> {
    println!("=== Basic Linear Program ===\n");

    println!("Problem: Maximize 3*x1 + 2*x2 + 5*x3");
    println!("Subject to:");
    println!("  2*x1 + x2 + 3*x3 <= 100");
    println!("  x1 + 2*x2 + x3 <= 80");
    println!("  x >= 0\n");

    let (profit, quantities) = solve()?;
    println!("Optimal profit: {profit:.4}");
    for i in 0..quantities.size() {
        println!("  x{} = {:.4}", i + 1, quantities[(i, 0)]);
    }
    Ok(())
}
