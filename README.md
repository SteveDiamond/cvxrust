# cvxrust

[![Crates.io](https://img.shields.io/crates/v/cvxrust.svg)](https://crates.io/crates/cvxrust)
[![Docs.rs](https://docs.rs/cvxrust/badge.svg)](https://docs.rs/cvxrust)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

A Disciplined Convex Programming (DCP) library for Rust, inspired by [CVXPY](https://www.cvxpy.org/).

cvxrust provides a domain-specific language for specifying convex optimization problems with automatic convexity verification and solving via the [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs) solver.

## Features

- **DCP Verification**: Automatically verifies problem convexity using disciplined convex programming rules
- **Rich Atom Library**: Norms, quadratic forms, exponential/log, element-wise operations, and more
- **Native QP Support**: Quadratic programs are solved directly (not reformulated as SOCPs)
- **Intuitive Constraint Syntax**: Use `constraint!` macro for natural `>=`, `<=`, `==` notation
- **Dual Variables**: Access shadow prices and sensitivity information
- **Sparse Matrix Support**: Efficient handling of large-scale problems

## Installation

For `cvxrust = "0.1"`, see the [published API](https://docs.rs/cvxrust/0.1.0/cvxrust/).
The examples below use a local checkout of the development version.

```toml
[dependencies]
cvxrust = { path = "../cvxrust" }
```

## Quick Start

```rust
use cvxrust::prelude::*;

fn main() -> Result<()> {
    // Minimize ||x||_2 subject to sum(x) = 1, x >= 0
    let x = variable(5);

    let solution = Problem::minimize(norm2(&x))
        .subject_to([
            constraint!((sum(&x)) == 1.0),
            constraint!(x >= 0.0),
        ])
        .solve()?;

    assert_eq!(solution.status, SolveStatus::Optimal);
    println!("Optimal value: {}", solution.value.unwrap());
    println!("x = {:?}", x.value(&solution)?);
    Ok(())
}
```

## Building and Testing

```bash
# Build the library
cargo build

# Run all tests
cargo test

# Run a specific test
cargo test test_name

# Run tests with output visible
cargo test -- --nocapture

# Run examples
cargo run --example portfolio
cargo run --example least_squares
cargo run --example quadratic_program

# Lint with clippy
cargo clippy

# Generate documentation
cargo doc --open
```

## Supported Problem Classes

| Problem Type | Objective | Constraints |
|-------------|-----------|-------------|
| **LP** | Linear | Linear equality/inequality |
| **QP** | Quadratic (convex) | Linear equality/inequality |
| **SOCP** | Linear | Second-order cone |
| **Exp Cone** | Exponential/log | Exponential cone |
| **Power Cone** | Powers/geo mean | Power cone |
| **Mixed** | Any convex | Combination of above |

## Expression Atoms

### Affine Operations
- Elementwise: `+`, `-`; `*` and `/` by constant scalars or arrays
- Aggregation: `sum`, `sum_axis`, `cumsum`, `cumsum_axis`
- Structural: `reshape`, `flatten`, `vstack`, `hstack`, `transpose`, `diag`
- Linear algebra: `matmul`, `dot`, `trace`
- Indexing: `index`, `slice`, `index_col`, `slice_cols`, `select`

### Convex Atoms
- Norms: `norm1`, `norm2`, `norm_inf`, `norm_fro`, `norm`
- Element-wise: `abs`, `pos`, `neg_part`, `exp`
- Aggregation: `maximum`
- Quadratic: `quad_form` (PSD), `sum_squares`, `quad_over_lin`
- Powers: `power` (`p > 1` or `p < 0`)

### Concave Atoms
- Aggregation: `minimum`
- Quadratic: `quad_form` (NSD)
- Logarithmic: `log`, `entropy`
- Powers: `power` (`0 < p < 1`), `sqrt`

## Variable Construction

```rust
// Simple vector variable
let x = variable(5);

// Matrix variable
let X = variable((3, 4));

// Scalar variable
let t = variable(());

// Named variable with bounds
let x = VariableBuilder::new(5)
    .name("x")
    .nonneg()  // x >= 0
    .build();
```

## Constraints

cvxrust provides the `constraint!` macro for natural constraint syntax:

```rust
use cvxrust::prelude::*;

let x = variable(5);

// Using constraint! macro (recommended)
let constraints = [
    constraint!(x >= 0.0),           // x >= 0
    constraint!(x <= 10.0),          // x <= 10
    constraint!((sum(&x)) == 1.0),   // sum(x) = 1
];

// Method syntax also available
let c1 = x.ge(0.0);   // x >= 0
let c2 = x.le(10.0);  // x <= 10
let c3 = sum(&x).eq(1.0);

// Second-order cone constraint: ||x||_2 <= t
let t = variable(());
let soc = Constraint::soc(t, x);
```

## Accessing Solutions

```rust
let solution = problem.solve()?;

// Check status
assert_eq!(solution.status, SolveStatus::Optimal);

// Get optimal objective value
let value = solution.value.unwrap();

// Get variable values
let x_val = x.value(&solution)?;

// Get scalar value
let t_val = t.value(&solution)?.as_scalar()?;

// Access dual variables (shadow prices)
let dual_0 = problem.constraints()[0].dual_value(&solution)?;
```

## Examples

### Least Squares
```rust
let x = variable(n);
let residual = matmul(&A, &x) - &b;
let solution = Problem::minimize(sum_squares(&residual)).solve()?;
```

### L1 Regularized Regression (Lasso)
```rust
let x = variable(n);
let loss = sum_squares(&(matmul(&A, &x) - &b));
let reg = norm1(&x);
let solution = Problem::minimize(loss + lambda * reg).solve()?;
```

### Portfolio Optimization
```rust
let w = variable(n);
let risk = quad_form(&w, &sigma);  // w^T Sigma w
let required_return = dot(&mu, &w).ge(target_return);

let solution = Problem::minimize(risk)
    .subject_to([
        required_return.clone(),
        constraint!((sum(&w)) == 1.0),
        constraint!(w >= 0.0),
    ])
    .solve()?;

// Access dual variable for return constraint (shadow price)
assert_eq!(solution.status, SolveStatus::Optimal);
let dual = required_return.dual_value(&solution)?.as_scalar()?;
println!("Marginal cost of increasing return: {}", dual);
```

### Logistic Regression
```rust
let theta = variable(n);
// log(1 + exp(-y * X theta)) using log-sum-exp
let solution = Problem::minimize(log_sum_exp_loss)
    .subject_to([constraint!((norm2(&theta)) <= C)])
    .solve()?;
```

## DCP Rules

cvxrust enforces [Disciplined Convex Programming](https://dcp.stanford.edu/) rules:

**Objective:**
- `minimize(convex)` or `maximize(concave)`

**Constraints:**
- `convex <= concave`
- `concave >= convex`
- `affine == affine`

Problems that violate DCP rules return `CvxError::NotDcp`.

## Architecture

```
Expression -> DCP Verification -> Canonicalization -> Matrix Stuffing -> Clarabel -> Solution
```

1. Build expression trees using atoms and operator overloads
2. Verify convexity via curvature and sign propagation
3. Transform to canonical form (LinExpr/QuadExpr + cone constraints)
4. Stuff into sparse matrices P, q, A, b
5. Solve with Clarabel and map solution back to variables

## License

Apache 2.0
