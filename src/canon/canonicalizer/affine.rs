/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Affine arithmetic, products, and reductions.

use nalgebra::DMatrix;
use nalgebra_sparse::CscMatrix;

use super::{CanonContext, CanonExpr, ConeConstraint};
use crate::atoms::broadcast::broadcast_exprs;
use crate::canon::lin_expr::LinExpr;
use crate::expr::{Array, Expr, ExprKind, Shape};
use crate::sparse::{csc_to_dense, dense_to_csc};

impl CanonContext<'_> {
    pub(super) fn canonicalize_constant(&self, value: Array, shape: Shape) -> LinExpr {
        let matrix = match value {
            Array::Scalar(v) => DMatrix::from_element(1, 1, v),
            Array::Dense(m) => m,
            Array::Sparse(s) => csc_to_dense(&s),
        };
        // Array storage alone cannot distinguish a vector from a column matrix.
        let mut lin = LinExpr::constant(
            matrix.reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols())),
        );
        lin.shape = shape;
        lin
    }

    pub(super) fn canonicalize_mul(
        &mut self,
        a: &Expr,
        b: &Expr,
        for_objective: bool,
    ) -> CanonExpr {
        let result_shape = a
            .shape()
            .broadcast(&b.shape())
            .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", a.shape(), b.shape()));
        // Direct ExprKind::Mul operands need the same broadcasting as operator-built ones.
        let (a, b) = broadcast_exprs(a.clone(), b.clone());
        let (a, b) = (&a, &b);

        // Variable-free nonlinear atoms can still introduce auxiliary coefficients.
        let a_is_const = a.curvature().is_constant();
        let b_is_const = b.curvature().is_constant();

        // Handle scalar multiplication first (most common case)
        let scalar_operand = scalar_constant_value(a)
            .map(|scalar| (scalar, b))
            .or_else(|| scalar_constant_value(b).map(|scalar| (scalar, a)));
        if let Some((scalar, other)) = scalar_operand {
            return match self.canonicalize_expr(other, for_objective) {
                CanonExpr::Linear(l) => CanonExpr::Linear(LinExpr {
                    shape: result_shape,
                    ..l.scale(scalar)
                }),
                CanonExpr::Quadratic(q) => CanonExpr::Quadratic(q.scale(scalar)),
            };
        }

        let (constant, other) = match (a_is_const, b_is_const) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            (true, true) => {
                let ca = self.canonicalize_expr(a, false).as_linear().clone();
                let cb = self.canonicalize_expr(b, false).as_linear().clone();
                let result = ca.constant.component_mul(&cb.constant);
                return CanonExpr::Linear(LinExpr {
                    coeffs: std::collections::HashMap::new(),
                    constant: result,
                    shape: result_shape,
                });
            }
            (false, false) => {
                panic!("cannot canonicalize product of two non-constant expressions")
            }
        };
        let constant = self.canonicalize_expr(constant, false).as_linear().clone();
        if constant.shape.is_scalar() {
            let scalar = constant.constant[(0, 0)];
            return match self.canonicalize_expr(other, for_objective) {
                CanonExpr::Linear(l) => CanonExpr::Linear(LinExpr {
                    shape: result_shape,
                    ..l.scale(scalar)
                }),
                CanonExpr::Quadratic(q) => CanonExpr::Quadratic(q.scale(scalar)),
            };
        }
        let other = self.canonicalize_expr(other, false).as_linear().clone();
        CanonExpr::Linear(LinExpr {
            shape: result_shape,
            ..self.elementwise_mul_const_lin(&constant.constant, &other)
        })
    }

    fn elementwise_mul_const_lin(&self, c: &DMatrix<f64>, lin: &LinExpr) -> LinExpr {
        // Element-wise multiplication: diag(c) lin
        // For flat representation, this scales each row of coefficients by corresponding c value
        let c_flat: Vec<f64> = c.iter().copied().collect();
        let size = lin.shape.size();
        assert_eq!(
            c_flat.len(),
            size,
            "elementwise multiplication requires matching sizes after broadcasting"
        );

        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &lin.coeffs {
            let coeff_dense = csc_to_dense(coeff);
            assert_eq!(
                coeff_dense.nrows(),
                size,
                "linear coefficient rows must match expression size"
            );
            let mut new_coeff = DMatrix::zeros(size, coeff_dense.ncols());
            for i in 0..size {
                for j in 0..coeff_dense.ncols() {
                    new_coeff[(i, j)] = c_flat[i] * coeff_dense[(i, j)];
                }
            }
            new_coeffs.insert(*var_id, dense_to_csc(&new_coeff));
        }

        let c_shaped = DMatrix::from_vec(lin.shape.rows(), lin.shape.cols(), c_flat);
        let new_const = c_shaped.component_mul(&lin.constant);

        LinExpr {
            coeffs: new_coeffs,
            constant: new_const,
            shape: lin.shape.clone(),
        }
    }

    pub(super) fn canonicalize_matmul(&mut self, a: &Expr, b: &Expr) -> CanonExpr {
        let a_is_const = a.curvature().is_constant();
        let b_is_const = b.curvature().is_constant();
        let result_shape = a.shape().matmul(&b.shape()).unwrap_or_else(|| {
            panic!(
                "cannot matrix-multiply shapes {} and {}",
                a.shape(),
                b.shape()
            )
        });

        if a_is_const && !b_is_const {
            // A is constant expression, B has variables: A B is affine in B
            let ca = self.canonicalize_expr(a, false).as_linear().clone();
            let cb = self.canonicalize_expr(b, false).as_linear().clone();
            let left = if a.shape().is_vector() {
                ca.constant.transpose()
            } else {
                ca.constant
            };
            let a_arr = Array::Dense(left);
            return CanonExpr::Linear(self.matmul_const_lin(&a_arr, &cb, result_shape));
        }
        if b_is_const && !a_is_const {
            // B is constant expression, A has variables: A B is affine in A
            let ca = self.canonicalize_expr(a, false).as_linear().clone();
            let cb = self.canonicalize_expr(b, false).as_linear().clone();
            let b_arr = Array::Dense(cb.constant);
            return CanonExpr::Linear(self.lin_matmul_const(&ca, &b_arr, result_shape));
        }
        if a_is_const && b_is_const {
            // Both constant - evaluate and return constant
            let ca = self.canonicalize_expr(a, false).as_linear().clone();
            let cb = self.canonicalize_expr(b, false).as_linear().clone();
            let left = if a.shape().is_vector() {
                ca.constant.transpose()
            } else {
                ca.constant
            };
            let result = left * cb.constant;
            return CanonExpr::Linear(LinExpr {
                coeffs: std::collections::HashMap::new(),
                constant: result.reshape_generic(
                    nalgebra::Dyn(result_shape.rows()),
                    nalgebra::Dyn(result_shape.cols()),
                ),
                shape: result_shape,
            });
        }
        panic!("cannot canonicalize matrix product of two non-constant expressions")
    }

    fn matmul_const_lin(&self, a: &Array, b: &LinExpr, shape: Shape) -> LinExpr {
        // For matrix expression A E where E has shape (m, n):
        // vec(A E) = kron(I_n, A) vec(E), where kron is the Kronecker product.
        // Transform each coefficient matrix C to kron(I_n, A) C.
        let a_mat = match a {
            Array::Dense(m) => m.clone(),
            Array::Scalar(v) => DMatrix::from_element(1, 1, *v),
            Array::Sparse(s) => csc_to_dense(s),
        };

        let p = a_mat.nrows(); // rows of A
        let m = b.shape.rows(); // rows of E (should equal a_mat.ncols())
        let n = b.shape.cols(); // cols of E and result

        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &b.coeffs {
            // Transform coefficient using Kronecker identity:
            // kron(I_n, A) c = vec(A reshape(c, m, n)) for each column c
            let coeff_dense = csc_to_dense(coeff);
            let var_size = coeff_dense.ncols();
            let new_size = p * n;

            let mut new_coeff_data = DMatrix::zeros(new_size, var_size);
            for j in 0..var_size {
                // Extract column j, reshape to (m, n), left-multiply by A, reshape back
                let col: Vec<f64> = (0..coeff_dense.nrows())
                    .map(|i| coeff_dense[(i, j)])
                    .collect();
                // Reshape to (m, n) - column-major order
                let mat = DMatrix::from_vec(m, n, col);
                // Left multiply by A
                let result = &a_mat * &mat;
                // Store back as column (column-major order)
                for (idx, val) in result.iter().enumerate() {
                    new_coeff_data[(idx, j)] = *val;
                }
            }
            new_coeffs.insert(*var_id, dense_to_csc(&new_coeff_data));
        }

        let new_const = (&a_mat * &b.constant)
            .reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols()));

        LinExpr {
            coeffs: new_coeffs,
            constant: new_const,
            shape,
        }
    }

    fn lin_matmul_const(&self, a: &LinExpr, b: &Array, shape: Shape) -> LinExpr {
        // For matrix expression E B where E has shape (m, n):
        // vec(E B) = kron(B^T, I_m) vec(E).
        // Transform each coefficient matrix C to kron(B^T, I_m) C.
        let b_mat = match b {
            Array::Dense(m) => m.clone(),
            Array::Scalar(v) => DMatrix::from_element(1, 1, *v),
            Array::Sparse(s) => csc_to_dense(s),
        };

        let (m, n) = if a.shape.is_vector() {
            (1, a.shape.size())
        } else {
            (a.shape.rows(), a.shape.cols())
        };
        let p = b_mat.ncols(); // cols of result

        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &a.coeffs {
            // Transform coefficient using Kronecker identity:
            // kron(B^T, I_m) c = vec(reshape(c, m, n) B) for each column c
            let coeff_dense = csc_to_dense(coeff);
            let var_size = coeff_dense.ncols();
            let new_size = m * p;

            let mut new_coeff_data = DMatrix::zeros(new_size, var_size);
            for j in 0..var_size {
                // Extract column j, reshape to (m, n), multiply by B, reshape back
                let col: Vec<f64> = (0..coeff_dense.nrows())
                    .map(|i| coeff_dense[(i, j)])
                    .collect();
                // Reshape to (m, n) - column-major order
                let mat = DMatrix::from_vec(m, n, col);
                // Right multiply by B
                let result = &mat * &b_mat;
                // Store back as column (column-major order)
                for (idx, val) in result.iter().enumerate() {
                    new_coeff_data[(idx, j)] = *val;
                }
            }
            new_coeffs.insert(*var_id, dense_to_csc(&new_coeff_data));
        }

        let left = a
            .constant
            .clone()
            .reshape_generic(nalgebra::Dyn(m), nalgebra::Dyn(n));
        let new_const = (left * &b_mat)
            .reshape_generic(nalgebra::Dyn(shape.rows()), nalgebra::Dyn(shape.cols()));

        LinExpr {
            coeffs: new_coeffs,
            constant: new_const,
            shape,
        }
    }

    pub(super) fn canonicalize_sum(&mut self, a: &Expr, axis: Option<usize>) -> CanonExpr {
        let ca = self.canonicalize_expr(a, false).as_linear().clone();
        if let Some(axis) = axis {
            return self.canonicalize_sum_axis_lin(&ca, axis);
        }

        // Sum all elements: multiply by ones vector
        let size = ca.size();
        let ones = DMatrix::from_element(1, size, 1.0);

        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &ca.coeffs {
            let new_coeff = dense_sparse_matmul(&ones, coeff);
            new_coeffs.insert(*var_id, new_coeff);
        }

        let flat_const = ca
            .constant
            .reshape_generic(nalgebra::Dyn(size), nalgebra::Dyn(1));
        let result = &ones * &flat_const;
        let new_const = DMatrix::from_element(1, 1, result[(0, 0)]);

        CanonExpr::Linear(LinExpr {
            coeffs: new_coeffs,
            constant: new_const,
            shape: Shape::scalar(),
        })
    }

    fn canonicalize_sum_axis_lin(&mut self, x: &LinExpr, axis: usize) -> CanonExpr {
        if x.shape.ndim() <= 1 {
            assert_eq!(axis, 0, "axis {} out of bounds for shape {}", axis, x.shape);
            return self.canonicalize_sum_lin(x);
        }

        let rows = x.shape.rows();
        let cols = x.shape.cols();
        let (out_size, mut s_rows, mut s_cols, mut s_vals) = match axis {
            0 => (cols, Vec::new(), Vec::new(), Vec::new()),
            1 => (rows, Vec::new(), Vec::new(), Vec::new()),
            _ => panic!("axis {} out of bounds for shape {}", axis, x.shape),
        };

        for col in 0..cols {
            for row in 0..rows {
                let input_idx = row + col * rows;
                let output_idx = if axis == 0 { col } else { row };
                s_rows.push(output_idx);
                s_cols.push(input_idx);
                s_vals.push(1.0);
            }
        }

        let selector =
            crate::sparse::triplets_to_csc(out_size, x.size(), &s_rows, &s_cols, &s_vals);

        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &x.coeffs {
            new_coeffs.insert(*var_id, crate::sparse::csc_matmul(&selector, coeff));
        }

        let flat_const = x
            .constant
            .clone()
            .reshape_generic(nalgebra::Dyn(x.size()), nalgebra::Dyn(1));
        let new_const = &selector * &flat_const;

        CanonExpr::Linear(LinExpr {
            coeffs: new_coeffs,
            constant: new_const,
            shape: Shape::vector(out_size),
        })
    }

    pub(super) fn canonicalize_trace(&mut self, a: &Expr) -> CanonExpr {
        let ca = self.canonicalize_expr(a, false).as_linear().clone();
        // Trace: sum of diagonal elements
        let n = ca.shape.rows().min(ca.shape.cols());
        let nrows = ca.shape.rows();

        // Sum diagonal of constant matrix
        let trace_const: f64 = (0..n).map(|i| ca.constant[(i, i)]).sum();

        // Sum diagonal elements of coefficient matrices
        // Diagonal position (i, i) in column-major order is at flat index i * nrows + i
        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &ca.coeffs {
            let coeff_dense = csc_to_dense(coeff);
            let var_size = coeff_dense.ncols();
            let mut new_coeff = DMatrix::zeros(1, var_size);

            for j in 0..var_size {
                let mut sum = 0.0;
                for i in 0..n {
                    let diag_idx = i * nrows + i; // column-major flat index for (i, i)
                    if diag_idx < coeff_dense.nrows() {
                        sum += coeff_dense[(diag_idx, j)];
                    }
                }
                new_coeff[(0, j)] = sum;
            }
            new_coeffs.insert(*var_id, dense_to_csc(&new_coeff));
        }

        CanonExpr::Linear(LinExpr {
            coeffs: new_coeffs,
            constant: DMatrix::from_element(1, 1, trace_const),
            shape: Shape::scalar(),
        })
    }

    pub(super) fn canonicalize_sum_lin(&mut self, x: &LinExpr) -> CanonExpr {
        let size = x.size();
        let ones = DMatrix::from_element(1, size, 1.0);

        let mut new_coeffs = std::collections::HashMap::new();
        for (var_id, coeff) in &x.coeffs {
            let new_coeff = dense_sparse_matmul(&ones, coeff);
            new_coeffs.insert(*var_id, new_coeff);
        }

        let flat_const = x
            .constant
            .clone()
            .reshape_generic(nalgebra::Dyn(size), nalgebra::Dyn(1));
        let result = &ones * &flat_const;
        let new_const = DMatrix::from_element(1, 1, result[(0, 0)]);

        CanonExpr::Linear(LinExpr {
            coeffs: new_coeffs,
            constant: new_const,
            shape: Shape::scalar(),
        })
    }

    pub(super) fn canonicalize_cumsum(&mut self, x: &Expr, axis: Option<usize>) -> CanonExpr {
        let axis = axis.unwrap_or(0);
        assert!(axis <= 1, "cumsum axis must be 0 or 1");

        let mut cx = self.canonicalize_expr(x, false).as_linear().clone();
        if cx
            .coeffs
            .values()
            .all(|coefficient| coefficient.values().iter().all(|&value| value == 0.0))
        {
            if axis == 0 {
                for j in 0..cx.constant.ncols() {
                    for i in 1..cx.constant.nrows() {
                        cx.constant[(i, j)] += cx.constant[(i - 1, j)];
                    }
                }
            } else {
                for j in 1..cx.constant.ncols() {
                    for i in 0..cx.constant.nrows() {
                        cx.constant[(i, j)] += cx.constant[(i, j - 1)];
                    }
                }
            }
            cx.coeffs.clear();
            return CanonExpr::Linear(cx);
        }
        let rows = cx.shape.rows();
        let cols = cx.shape.cols();
        let (_, y) = self.new_aux_var(cx.shape.clone());

        // Enforce y[i] - y[previous] = x[i], resetting at each axis boundary.
        for col in 0..cols {
            for row in 0..rows {
                let i = row + col * rows;
                let previous = match axis {
                    0 if row > 0 => Some(i - 1),
                    1 if col > 0 => Some(i - rows),
                    _ => None,
                };
                let yi = self.extract_element(&y, i);
                let xi = self.extract_element(&cx, i);
                let mut diff = yi.add(&xi.scale(-1.0));
                if let Some(previous) = previous {
                    let yi_prev = self.extract_element(&y, previous);
                    diff = diff.add(&yi_prev.scale(-1.0));
                }
                self.constraints.push(ConeConstraint::Zero { a: diff });
            }
        }

        CanonExpr::Linear(y)
    }
}

fn dense_sparse_matmul(dense: &DMatrix<f64>, sparse: &CscMatrix<f64>) -> CscMatrix<f64> {
    // Multiply a dense matrix by a sparse matrix.
    // nalgebra_sparse does not support this product directly.
    // A more efficient implementation would iterate through sparse columns.
    // For medium-scale problems (100-10k variables), this is acceptable.
    let result = dense * csc_to_dense(sparse);
    dense_to_csc(&result)
}

fn scalar_constant_value(expr: &Expr) -> Option<f64> {
    match expr.kind() {
        ExprKind::Constant(c) => c.value.scalar_entry(),
        ExprKind::Promote(a, _) => scalar_constant_value(a),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::canon::{VariableDomains, canonicalize};
    use crate::prelude::*;
    use crate::problem::tests::{assert_infeasible, solve};
    use nalgebra::DMatrix;

    #[test]
    fn constant_products_preserve_shapes_and_domains() {
        let x = variable(());
        let nonnegative = x.with_variable_data(|v| v.nonneg = true);
        for zero in [0.0 * &nonnegative, quad_form(&nonnegative, &constant(0.0))] {
            for (left_shape, right_shape, expected) in [
                (Shape::vector(2), Shape::matrix(2, 1), 5.0),
                (Shape::matrix(2, 1), Shape::vector(2), 5.0),
                (Shape::vector(2), Shape::vector(2), 5.0),
                (Shape::matrix(2, 1), Shape::matrix(2, 1), 5.0),
                (Shape::matrix(1, 2), Shape::matrix(1, 2), 5.0),
                (Shape::scalar(), Shape::scalar(), 2.0),
            ] {
                let a = promote(&zero, left_shape) + constant(1.0);
                let b = if right_shape.is_scalar() {
                    &zero + constant(2.0)
                } else {
                    reshape(&constant(vec![2.0, 3.0]), right_shape)
                };
                for product in [&a * &b, &b * &a] {
                    let objective = if product.shape().is_vector() {
                        sum(&diag(&product))
                    } else {
                        sum(&product)
                    };
                    solve(
                        &Problem::minimize(objective.clone()).subject_to([x.eq(1.0)]),
                        expected,
                    );
                    let canonical = canonicalize(&product, false, &mut VariableDomains::default());
                    assert_eq!(canonical.expr.as_linear().shape, product.shape());
                    let infeasible = Problem::minimize(objective).subject_to([x.le(-1.0)]);
                    assert_infeasible(infeasible);
                }
            }
        }
    }

    #[test]
    fn linear_products_preserve_vector_shape() {
        let x = variable((2, 1));
        let coefficients = reshape(&constant(vec![2.0, 3.0]), 2);
        let scalar = promote(&constant(2.0), 2);
        let column = constant(DMatrix::from_vec(2, 1, vec![2.0, 3.0]));
        for (product, expected) in [
            (&scalar * &column, 10.0),
            (&column * &scalar, 10.0),
            (&coefficients * &x, 5.0),
            (&x * &coefficients, 5.0),
        ] {
            assert_eq!(product.shape(), Shape::vector(2));
            solve(
                &Problem::minimize(sum(&diag(&product))).subject_to([x.eq(1.0)]),
                expected,
            );
            let canonical = canonicalize(&product, false, &mut VariableDomains::default());
            assert_eq!(canonical.expr.as_linear().shape, product.shape());
        }
    }

    #[test]
    fn cumulative_constant_multipliers_preserve_values_and_domains() {
        let x = variable(());
        let zero = quad_form(&x.with_variable_data(|v| v.nonneg = true), &constant(0.0));
        let y = variable(2);
        let matrix = variable((2, 2));
        let coefficients = cumsum(&(&zero + constant(vec![1.0, 2.0])));
        let matrix_constant = &zero + constant(DMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
        let row_sums = cumsum(&matrix_constant);
        let column_sums = cumsum_axis(&matrix_constant, 1);
        for (objective, expected) in [
            (cumsum(&(&zero + constant(2.0))) * &x, 6.0),
            (sum(&(&coefficients * &y)), 4.0),
            (sum(&(&y * &coefficients)), 4.0),
            (matmul(&transpose(&coefficients), &y), 4.0),
            (matmul(&transpose(&y), &coefficients), 4.0),
            (sum(&(cumsum(&coefficients) * &y)), 5.0),
            (sum(&(&row_sums * &matrix)), 14.0),
            (sum(&matmul(&row_sums, &y)), 14.0),
            (sum(&(&column_sums * &matrix)), 13.0),
        ] {
            solve(
                &Problem::minimize(objective.clone()).subject_to([
                    x.eq(3.0),
                    y.eq(1.0),
                    matrix.eq(1.0),
                ]),
                expected,
            );
            let infeasible =
                Problem::minimize(objective).subject_to([x.le(-1.0), y.eq(1.0), matrix.eq(1.0)]);
            assert_infeasible(infeasible);
        }
    }
}
