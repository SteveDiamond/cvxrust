/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Matrix stuffing: converts canonicalized expressions to solver format.
//!
//! This module builds the matrices `(P, q, A, b)` and cone specifications
//! required by Clarabel from the canonicalized problem.

use std::collections::HashMap;
use std::ops::Range;

use nalgebra_sparse::CscMatrix;

use crate::canon::{ConeConstraint, LinExpr, QuadExpr};
use crate::error::{CvxError, Result};
use crate::expr::{ExprId, Shape};
use crate::sparse::{csc_from_triplets, csc_scale};

/// A cone block in the order of the rows of `A x + s = b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cone {
    /// Equality constraints, with the given dimension.
    Zero(usize),
    /// Nonnegative orthant, with the given dimension.
    Nonnegative(usize),
    /// Second-order cone, including the leading scalar in its dimension.
    SecondOrder(usize),
    /// Three-dimensional exponential cone.
    Exponential,
    /// Three-dimensional power cone, with its exponent `alpha`.
    Power(f64),
}

impl Cone {
    fn dimension(&self) -> usize {
        match self {
            Self::Zero(n) | Self::Nonnegative(n) | Self::SecondOrder(n) => *n,
            Self::Exponential | Self::Power(_) => 3,
        }
    }
}

/// Positions in the column-major primal vector.
#[derive(Debug)]
pub(crate) struct VariableMap {
    pub positions: HashMap<ExprId, (usize, Shape)>,
    total_vars: usize,
}

impl VariableMap {
    pub fn from_vars(vars: &[(ExprId, Shape)]) -> Self {
        let mut positions = HashMap::with_capacity(vars.len());
        let mut total_vars = 0;
        for (id, shape) in vars {
            positions.insert(*id, (total_vars, shape.clone()));
            total_vars += shape.size();
        }
        Self {
            positions,
            total_vars,
        }
    }

    pub fn get(&self, id: ExprId) -> Option<(usize, usize)> {
        self.positions
            .get(&id)
            .map(|(start, shape)| (*start, shape.size()))
    }
}

/// Stuffed problem ready for Clarabel.
#[derive(Debug)]
pub(crate) struct StuffedProblem {
    /// Quadratic cost matrix `P` (`n x n`, symmetric).
    pub p: CscMatrix<f64>,
    /// Linear cost vector `q` of length `n`.
    pub q: Vec<f64>,
    /// Constraint matrix `A` (`m x n`).
    pub a: CscMatrix<f64>,
    /// Constraint vector `b` of length `m`.
    pub b: Vec<f64>,
    /// Cone blocks in solver row order.
    pub cones: Vec<Cone>,
    /// Solver row ranges for input cone constraints, in their original order.
    pub constraint_rows: Vec<Range<usize>>,
    /// Variable mapping for solution recovery.
    pub var_map: VariableMap,
    /// Constant offset in objective.
    pub objective_offset: f64,
}

impl StuffedProblem {
    // Validate after assembly so unused entries can be sliced away and
    // arithmetic overflow in the generated coefficients is still detected.
    pub(crate) fn validate(&self) -> Result<()> {
        for (name, values) in [
            ("P", self.p.values()),
            ("q", self.q.as_slice()),
            ("A", self.a.values()),
            ("b", self.b.as_slice()),
            (
                "objective offset",
                std::slice::from_ref(&self.objective_offset),
            ),
        ] {
            if values.iter().any(|v| !v.is_finite()) {
                return Err(CvxError::InvalidProblem(format!(
                    "Compiled {name} contains a nonfinite value"
                )));
            }
        }
        for cone in &self.cones {
            if let Cone::Power(alpha) = *cone {
                if !(0.0 < alpha && alpha < 1.0) {
                    return Err(CvxError::InvalidProblem(
                        "Power cone exponent must be strictly between 0 and 1".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Build the stuffed problem from canonicalized components.
pub(crate) fn stuff_problem(
    objective: &QuadExpr,
    constraints: &[ConeConstraint],
    variables: &[(ExprId, Shape)],
) -> StuffedProblem {
    let var_map = VariableMap::from_vars(variables);

    // Build objective: q vector and P matrix
    let (p, q) = stuff_objective(objective, &var_map);

    // Build constraints: A matrix, b vector, cone dims
    let (a, b, cones, constraint_rows) = stuff_constraints(constraints, &var_map);

    StuffedProblem {
        p,
        q,
        a,
        b,
        cones,
        constraint_rows,
        var_map,
        objective_offset: objective.constant,
    }
}

/// Stuff the objective into `P` and `q`.
fn stuff_objective(objective: &QuadExpr, var_map: &VariableMap) -> (CscMatrix<f64>, Vec<f64>) {
    let n = var_map.total_vars;

    // Build q vector from linear term
    // The coefficient matrix for an objective has shape (output_size x var_size).
    // For a scalar objective, it's (1 x var_size), so each column corresponds to
    // a variable component. We need to sum over rows (usually just row 0 for scalar).
    let mut q = vec![0.0; n];
    for (var_id, coeff) in &objective.linear.coeffs {
        if let Some((start, size)) = var_map.get(*var_id) {
            for (_row, col, val) in coeff.triplet_iter() {
                // col is the variable component index within this variable
                if col < size {
                    q[start + col] += *val;
                }
            }
        }
    }

    // Build P matrix from quadratic terms
    let mut p_rows = Vec::new();
    let mut p_cols = Vec::new();
    let mut p_vals = Vec::new();

    for ((var_i, var_j), coeff) in &objective.quad_coeffs {
        if let (Some((start_i, _)), Some((start_j, _))) = (var_map.get(*var_i), var_map.get(*var_j))
        {
            for (row, col, val) in coeff.triplet_iter() {
                let global_row = start_i + row;
                let global_col = start_j + col;
                // P should be symmetric; Clarabel expects upper triangle only.
                // Since P is already symmetric, only keep upper triangle entries
                // (don't swap lower entries - they would double-count).
                if global_row <= global_col {
                    p_rows.push(global_row);
                    p_cols.push(global_col);
                    p_vals.push(*val);
                }
                // Skip lower triangle entries - the upper triangle already has them
            }
        }
    }

    let p = csc_from_triplets(n, n, p_rows, p_cols, p_vals);

    // Clarabel uses objective (1/2) x^T P x + q^T x, so we scale P by 2
    // to get our intended objective x^T P x + q^T x
    let p_scaled = csc_scale(&p, 2.0);

    (p_scaled, q)
}

/// Stuff constraints into `A`, `b`, and cone dimensions.
fn stuff_constraints(
    constraints: &[ConeConstraint],
    var_map: &VariableMap,
) -> (CscMatrix<f64>, Vec<f64>, Vec<Cone>, Vec<Range<usize>>) {
    // Separate constraints by type
    let mut zeros = Vec::new();
    let mut nonnegs = Vec::new();
    let mut socs = Vec::new();
    let mut exps = Vec::new();
    let mut powers = Vec::new();

    for (idx, c) in constraints.iter().enumerate() {
        match c {
            ConeConstraint::Zero { a } => zeros.push((idx, a)),
            ConeConstraint::Nonnegative { a } => nonnegs.push((idx, a)),
            ConeConstraint::SecondOrder { t, x } => socs.push((idx, t, x)),
            ConeConstraint::Exponential { x, y, z } => exps.push((idx, x, y, z)),
            ConeConstraint::Power { x, y, z, alpha } => powers.push((idx, x, y, z, *alpha)),
        }
    }

    // Calculate dimensions
    let zero_rows: usize = zeros.iter().map(|(_, e)| e.size()).sum();
    let nonneg_rows: usize = nonnegs.iter().map(|(_, e)| e.size()).sum();
    let mut cones = Vec::new();
    if zero_rows != 0 {
        cones.push(Cone::Zero(zero_rows));
    }
    if nonneg_rows != 0 {
        cones.push(Cone::Nonnegative(nonneg_rows));
    }
    cones.extend(
        socs.iter()
            .map(|(_, t, x)| Cone::SecondOrder(t.size() + x.size())),
    );
    cones.extend(std::iter::repeat_n(Cone::Exponential, exps.len()));
    cones.extend(powers.iter().map(|(_, _, _, _, alpha)| Cone::Power(*alpha)));
    let total_rows = cones.iter().map(Cone::dimension).sum();

    let mut assembly = ConstraintAssembly::new(var_map, total_rows, constraints.len());

    // Equalities use A = coefficients and b = -constant.
    for (idx, expr) in zeros {
        assembly.append_constraint(idx, &[expr], false);
    }

    // Other cones use A = -coefficients and b = constant, so their
    // affine expressions appear in the slack s of A x + s = b.
    for (idx, expr) in nonnegs {
        assembly.append_constraint(idx, &[expr], true);
    }
    for (idx, t, x) in socs {
        assembly.append_constraint(idx, &[t, x], true);
    }
    for (idx, x, y, z) in exps {
        assembly.append_constraint(idx, &[x, y, z], true);
    }
    for (idx, x, y, z, _alpha) in powers {
        assembly.append_constraint(idx, &[x, y, z], true);
    }

    let (a, b, constraint_rows) = assembly.finish();
    (a, b, cones, constraint_rows)
}

/// Shared matrix buffers and row accounting for cone constraint assembly.
struct ConstraintAssembly<'a> {
    var_map: &'a VariableMap,
    a_rows: Vec<usize>,
    a_cols: Vec<usize>,
    a_vals: Vec<f64>,
    b: Vec<f64>,
    row_offset: usize,
    constraint_rows: Vec<Range<usize>>,
}

impl<'a> ConstraintAssembly<'a> {
    fn new(var_map: &'a VariableMap, total_rows: usize, num_constraints: usize) -> Self {
        Self {
            var_map,
            a_rows: Vec::new(),
            a_cols: Vec::new(),
            a_vals: Vec::new(),
            b: vec![0.0; total_rows],
            row_offset: 0,
            constraint_rows: vec![0..0; num_constraints],
        }
    }

    fn append_constraint(&mut self, index: usize, expressions: &[&LinExpr], negate: bool) {
        let start = self.row_offset;
        for expr in expressions {
            self.append_expr(expr, negate);
        }
        self.constraint_rows[index] = start..self.row_offset;
    }

    fn append_expr(&mut self, expr: &LinExpr, negate: bool) {
        let sign = if negate { -1.0 } else { 1.0 };

        for (var_id, coeff) in &expr.coeffs {
            if let Some((col_start, _)) = self.var_map.get(*var_id) {
                for (row, col, val) in coeff.triplet_iter() {
                    self.a_rows.push(self.row_offset + row);
                    self.a_cols.push(col_start + col);
                    self.a_vals.push(*val * sign);
                }
            }
        }

        let size = expr.size();
        for i in 0..expr.constant.nrows() {
            for j in 0..expr.constant.ncols() {
                let idx = i + j * expr.constant.nrows();
                if idx < size {
                    let value = expr.constant[(i, j)];
                    self.b[self.row_offset + idx] = if negate { value } else { -value };
                }
            }
        }
        self.row_offset += size;
    }

    fn finish(self) -> (CscMatrix<f64>, Vec<f64>, Vec<Range<usize>>) {
        let a = csc_from_triplets(
            self.b.len(),
            self.var_map.total_vars,
            self.a_rows,
            self.a_cols,
            self.a_vals,
        );
        (a, self.b, self.constraint_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::ExprId;
    use nalgebra::DMatrix;

    #[test]
    fn test_mixed_cone_slacks_preserve_variables_and_row_mapping() {
        let x_id = ExprId::new();
        let t_id = ExprId::new();
        let x_shape = Shape::matrix(2, 3);
        let x = LinExpr::variable(x_id, x_shape.clone());
        let t = LinExpr::variable(t_id, Shape::scalar());
        let shifted_x = x.add(&LinExpr::constant(DMatrix::from_column_slice(
            2,
            3,
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        )));
        let constraints = vec![
            ConeConstraint::Power {
                x: t.add(&LinExpr::scalar(1.0)),
                y: t.add(&LinExpr::scalar(2.0)),
                z: t.add(&LinExpr::scalar(3.0)),
                alpha: 0.5,
            },
            ConeConstraint::Nonnegative {
                a: shifted_x.clone(),
            },
            ConeConstraint::SecondOrder {
                t: t.add(&LinExpr::scalar(1.0)),
                x,
            },
            ConeConstraint::Exponential {
                x: t.clone(),
                y: t.add(&LinExpr::scalar(1.0)),
                z: t.add(&LinExpr::scalar(2.0)),
            },
            ConeConstraint::Zero { a: shifted_x },
            ConeConstraint::Nonnegative {
                a: LinExpr::zeros(Shape::vector(0)),
            },
        ];
        let objective = QuadExpr::from_linear(LinExpr::scalar(0.0));
        let stuffed = stuff_problem(
            &objective,
            &constraints,
            &[(x_id, x_shape), (t_id, Shape::scalar())],
        );

        // Recover s = b - A x using column-major matrix variable values.
        let primal = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let mut slack = stuffed.b.clone();
        for (row, col, value) in stuffed.a.triplet_iter() {
            slack[row] -= value * primal[col];
        }
        let expected: &[&[f64]] = &[
            &[8.0, 9.0, 10.0],
            &[11.0, 22.0, 33.0, 44.0, 55.0, 66.0],
            &[8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[7.0, 8.0, 9.0],
            &[-11.0, -22.0, -33.0, -44.0, -55.0, -66.0],
            &[],
        ];
        assert_eq!(
            stuffed.constraint_rows,
            vec![22..25, 6..12, 12..19, 19..22, 0..6, 12..12]
        );
        assert_eq!(
            stuffed.cones,
            vec![
                Cone::Zero(6),
                Cone::Nonnegative(6),
                Cone::SecondOrder(7),
                Cone::Exponential,
                Cone::Power(0.5)
            ]
        );
        for (rows, expected_slack) in stuffed.constraint_rows.iter().zip(expected) {
            assert_eq!(&slack[rows.clone()], *expected_slack);
        }
    }

    #[test]
    fn test_constraint_rows_recover_original_cone_constants() {
        // Deliberately mix cone types and repeat cones with different row counts.
        let constraints = vec![
            ConeConstraint::Power {
                x: LinExpr::scalar(31.0),
                y: LinExpr::scalar(32.0),
                z: LinExpr::scalar(33.0),
                alpha: 0.5,
            },
            ConeConstraint::Nonnegative {
                a: LinExpr::constant(DMatrix::from_column_slice(2, 2, &[11.0, 12.0, 13.0, 14.0])),
            },
            ConeConstraint::SecondOrder {
                t: LinExpr::scalar(21.0),
                x: LinExpr::constant(DMatrix::from_column_slice(2, 1, &[22.0, 23.0])),
            },
            ConeConstraint::Exponential {
                x: LinExpr::scalar(41.0),
                y: LinExpr::scalar(42.0),
                z: LinExpr::scalar(43.0),
            },
            ConeConstraint::Zero {
                a: LinExpr::constant(DMatrix::from_column_slice(
                    2,
                    3,
                    &[51.0, 52.0, 53.0, 54.0, 55.0, 56.0],
                )),
            },
            ConeConstraint::Nonnegative {
                a: LinExpr::scalar(61.0),
            },
            ConeConstraint::SecondOrder {
                t: LinExpr::scalar(71.0),
                x: LinExpr::constant(DMatrix::from_column_slice(3, 1, &[72.0, 73.0, 74.0])),
            },
        ];
        let objective = QuadExpr::from_linear(LinExpr::scalar(0.0));
        let stuffed = stuff_problem(&objective, &constraints, &[]);

        assert_eq!(stuffed.constraint_rows.len(), constraints.len());
        let mut covered = vec![false; stuffed.b.len()];
        for (constraint, rows) in constraints.iter().zip(&stuffed.constraint_rows) {
            let expected: Vec<f64> = match constraint {
                ConeConstraint::Zero { a } => a.constant.iter().map(|value| -value).collect(),
                ConeConstraint::Nonnegative { a } => a.constant.iter().copied().collect(),
                ConeConstraint::SecondOrder { t, x } => t
                    .constant
                    .iter()
                    .chain(x.constant.iter())
                    .copied()
                    .collect(),
                ConeConstraint::Exponential { x, y, z } | ConeConstraint::Power { x, y, z, .. } => {
                    x.constant
                        .iter()
                        .chain(y.constant.iter())
                        .chain(z.constant.iter())
                        .copied()
                        .collect()
                }
            };
            assert_eq!(
                &stuffed.b[rows.clone()],
                expected.as_slice(),
                "{constraint:?}"
            );
            for row in rows.clone() {
                assert!(
                    !covered[row],
                    "solver row {row} belongs to multiple constraints"
                );
                covered[row] = true;
            }
        }
        assert!(covered.iter().all(|&covered| covered));
    }

    #[test]
    fn test_variable_map() {
        let vars = vec![
            (ExprId::new(), Shape::vector(3)),
            (ExprId::new(), Shape::vector(2)),
        ];
        let map = VariableMap::from_vars(&vars);
        assert_eq!(map.total_vars, 5);
    }

    #[test]
    fn test_cone_dimensions() {
        let mut cones = vec![
            Cone::Zero(2),
            Cone::Nonnegative(3),
            Cone::SecondOrder(4),
            Cone::SecondOrder(5),
        ];
        assert_eq!(cones.iter().map(Cone::dimension).sum::<usize>(), 14);
        cones.extend([
            Cone::Exponential,
            Cone::Exponential,
            Cone::Power(0.5),
            Cone::Power(0.7),
        ]);
        assert_eq!(cones.iter().map(Cone::dimension).sum::<usize>(), 26);
    }
}
