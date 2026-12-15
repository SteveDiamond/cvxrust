/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Core expression types for cvxrust.
//!
//! The `Expr` enum represents all possible expressions in the DCP framework.
//! Expressions form an immutable DAG (directed acyclic graph) using `Arc` for sharing.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub use super::array::Array;
pub use super::indexing::{AxisIndex, IndexSpec};
use super::shape::Shape;

/// Unique identifier for expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExprId(u64);

impl ExprId {
    /// Generate a new unique ID.
    pub fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        ExprId(NEXT_ID.fetch_add(1, Ordering::SeqCst))
    }

    /// Get the raw ID value.
    pub fn raw(&self) -> u64 {
        self.0
    }
}

impl Default for ExprId {
    fn default() -> Self {
        Self::new()
    }
}

/// Data for a variable expression.
#[derive(Debug, Clone)]
pub struct VariableData {
    /// Unique identifier.
    pub id: ExprId,
    /// Shape of the variable.
    pub shape: Shape,
    /// Optional name for display.
    pub name: Option<String>,
    /// Variable is constrained to be non-negative.
    pub nonneg: bool,
    /// Variable is constrained to be non-positive.
    pub nonpos: bool,
}

/// Data for a constant expression.
#[derive(Debug, Clone)]
pub struct ConstantData {
    /// Unique identifier.
    pub id: ExprId,
    /// The constant value.
    pub value: Array,
}

impl ConstantData {
    /// Get the shape of the constant.
    pub fn shape(&self) -> Shape {
        self.value.shape()
    }
}

/// The core expression type - an algebraic data type.
///
/// All expressions are immutable and use `Arc` for efficient sharing.
/// This allows building expression DAGs without copying.
#[derive(Debug, Clone)]
pub enum Expr {
    // Leaf nodes
    /// A decision variable.
    Variable(VariableData),
    /// A constant value.
    Constant(ConstantData),

    // Affine atoms
    /// Elementwise addition with broadcasting: `a + b`.
    Add(Arc<Expr>, Arc<Expr>),
    /// Elementwise negation: `-a`.
    Neg(Arc<Expr>),
    /// Elementwise multiplication with broadcasting: `a * b`.
    ///
    /// DCP requires a constant operand. Use [`Expr::MatMul`] for matrix multiplication.
    Mul(Arc<Expr>, Arc<Expr>),
    /// Promote a scalar-like expression to a larger shape.
    Promote(Arc<Expr>, Shape),
    /// Summation with optional axis.
    Sum(Arc<Expr>, Option<usize>),
    /// Reshape to new shape.
    Reshape(Arc<Expr>, Shape),
    /// Indexing/slicing.
    Index(Arc<Expr>, IndexSpec),
    /// Vertical stack: `[a; b; ...]`.
    VStack(Vec<Arc<Expr>>),
    /// Horizontal stack: `[a, b, ...]`.
    HStack(Vec<Arc<Expr>>),
    /// Transpose.
    Transpose(Arc<Expr>),
    /// Matrix trace.
    Trace(Arc<Expr>),
    /// Matrix-vector or matrix-matrix multiplication.
    MatMul(Arc<Expr>, Arc<Expr>),

    // Nonlinear atoms
    /// L1 norm of all entries.
    Norm1(Arc<Expr>),
    /// Euclidean norm of all entries.
    Norm2(Arc<Expr>),
    /// Largest absolute entry.
    NormInf(Arc<Expr>),
    /// Absolute value (elementwise).
    Abs(Arc<Expr>),
    /// Positive part: `max(x, 0)` (elementwise).
    Pos(Arc<Expr>),
    /// Negative part: `max(-x, 0)` (elementwise).
    NegPart(Arc<Expr>),
    /// Maximum of expressions.
    Maximum(Vec<Arc<Expr>>),
    /// Minimum of expressions.
    Minimum(Vec<Arc<Expr>>),
    /// Quadratic form: `x^T P x`.
    QuadForm(Arc<Expr>, Arc<Expr>),
    /// Sum of squares of all entries.
    SumSquares(Arc<Expr>),
    /// `sum_squares(x) / y` for scalar `y`.
    QuadOverLin(Arc<Expr>, Arc<Expr>),
    /// Exponential: `exp(x)` (elementwise).
    Exp(Arc<Expr>),
    /// Natural logarithm: `log(x)` (elementwise).
    Log(Arc<Expr>),
    /// Entropy: `-x * log(x)` (elementwise).
    Entropy(Arc<Expr>),
    /// Power: `x^p` (elementwise).
    Power(Arc<Expr>, f64),

    // Additional affine atoms
    /// Cumulative sum preserving shape: `None` or `Some(0)` accumulates down
    /// each matrix column, and `Some(1)` accumulates across each row.
    Cumsum(Arc<Expr>, Option<usize>),
    /// Diagonal matrix from vector (or diagonal of matrix).
    Diag(Arc<Expr>),
}

impl Expr {
    /// Get the shape of the expression.
    pub fn shape(&self) -> Shape {
        self.try_shape().unwrap_or_else(|error| panic!("{error}"))
    }

    // Only descend into operands needed for the output shape. Store unfinished
    // operations on the heap so a long sum does not consume a frame per term.
    pub(crate) fn try_shape(&self) -> crate::Result<Shape> {
        type Combine = fn(&Shape, &Shape) -> crate::Result<Shape>;
        enum Pending<'a> {
            Right(&'a Expr, Combine),
            Combine(Shape, Combine),
            Sum(usize),
            Index(&'a IndexSpec),
            Transpose,
            Diag,
            Matrix,
        }

        let mut pending = Vec::new();
        let mut expr = self;
        'visit: loop {
            let mut shape = match expr {
                Expr::Variable(v) => v.shape.clone(),
                Expr::Constant(c) => c.shape(),
                Expr::Promote(_, shape) | Expr::Reshape(_, shape) => shape.clone(),
                Expr::Sum(_, None)
                | Expr::Trace(_)
                | Expr::Norm1(_)
                | Expr::Norm2(_)
                | Expr::NormInf(_)
                | Expr::QuadForm(_, _)
                | Expr::SumSquares(_)
                | Expr::QuadOverLin(_, _) => Shape::scalar(),
                Expr::Neg(a)
                | Expr::Abs(a)
                | Expr::Pos(a)
                | Expr::NegPart(a)
                | Expr::Exp(a)
                | Expr::Log(a)
                | Expr::Entropy(a)
                | Expr::Power(a, _)
                | Expr::Cumsum(a, _) => {
                    expr = a;
                    continue;
                }
                Expr::Add(a, b) | Expr::Mul(a, b) => {
                    pending.push(Pending::Right(b, Shape::try_broadcast));
                    expr = a;
                    continue;
                }
                Expr::MatMul(a, b) => {
                    pending.push(Pending::Right(b, Shape::try_matmul));
                    expr = a;
                    continue;
                }
                Expr::Sum(a, Some(axis)) => {
                    pending.push(Pending::Sum(*axis));
                    expr = a;
                    continue;
                }
                Expr::Index(a, spec) => {
                    pending.push(Pending::Index(spec));
                    expr = a;
                    continue;
                }
                Expr::Transpose(a) => {
                    pending.push(Pending::Transpose);
                    expr = a;
                    continue;
                }
                Expr::Diag(a) => {
                    pending.push(Pending::Diag);
                    expr = a;
                    continue;
                }
                Expr::VStack(exprs)
                | Expr::HStack(exprs)
                | Expr::Maximum(exprs)
                | Expr::Minimum(exprs) => {
                    if let Some((first, rest)) = exprs.split_first() {
                        let combine: Combine = match expr {
                            Expr::VStack(_) => Shape::try_vstack,
                            Expr::HStack(_) => Shape::try_hstack,
                            _ => Shape::try_broadcast,
                        };
                        pending.extend(rest.iter().rev().map(|e| Pending::Right(e, combine)));
                        if matches!(expr, Expr::VStack(_) | Expr::HStack(_)) {
                            pending.push(Pending::Matrix);
                        }
                        expr = first;
                        continue;
                    }
                    Shape::scalar()
                }
            };
            while let Some(op) = pending.pop() {
                shape = match op {
                    Pending::Right(right, combine) => {
                        pending.push(Pending::Combine(shape, combine));
                        expr = right;
                        continue 'visit;
                    }
                    Pending::Combine(left, combine) => combine(&left, &shape)?,
                    Pending::Sum(axis) => shape.try_sum_axis(axis)?,
                    Pending::Index(spec) => spec.try_output_shape(&shape)?,
                    Pending::Transpose => shape.transpose(),
                    Pending::Diag if shape.is_vector() => Shape::matrix(shape.rows(), shape.rows()),
                    Pending::Diag => Shape::vector(shape.rows().min(shape.cols())),
                    Pending::Matrix => Shape::matrix(shape.rows(), shape.cols()),
                };
            }
            return Ok(shape);
        }
    }

    /// Get the unique ID if this is a variable.
    pub fn variable_id(&self) -> Option<ExprId> {
        match self {
            Expr::Variable(v) => Some(v.id),
            _ => None,
        }
    }

    /// Check if this expression is a constant.
    pub fn is_constant(&self) -> bool {
        matches!(self, Expr::Constant(_))
    }

    /// Check if this expression is a variable.
    pub fn is_variable(&self) -> bool {
        matches!(self, Expr::Variable(_))
    }

    /// Get the constant value if this is a constant expression.
    pub fn constant_value(&self) -> Option<&Array> {
        match self {
            Expr::Constant(c) => Some(&c.value),
            _ => None,
        }
    }

    /// Collect all variables in this expression.
    pub fn variables(&self) -> Vec<ExprId> {
        let mut vars = Vec::new();
        self.visit(&mut |node| {
            if let Some(id) = node.variable_id() {
                vars.push(id);
            }
        });
        vars.sort_by_key(|id| id.0);
        vars.dedup();
        vars
    }
}

// Convenient From implementations for automatic conversion
impl From<f64> for Expr {
    fn from(value: f64) -> Self {
        crate::expr::constant(value)
    }
}

impl From<i32> for Expr {
    fn from(value: i32) -> Self {
        crate::expr::constant(value as f64)
    }
}

impl From<&Expr> for Expr {
    fn from(expr: &Expr) -> Self {
        expr.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expr_id() {
        let id1 = ExprId::new();
        let id2 = ExprId::new();
        assert_ne!(id1, id2);
    }

    #[test]
    fn test_shape_of_long_sum() {
        let x = crate::expr::variable(());
        let sum = (0..400).fold(x.clone(), |acc, _| acc + &x);
        assert!(sum.shape().is_scalar());
    }

    #[test]
    fn test_variable_shape() {
        let var = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::vector(5),
            name: Some("x".to_string()),
            nonneg: false,
            nonpos: false,
        });
        assert_eq!(var.shape(), Shape::vector(5));
        assert!(var.is_variable());
    }

    #[test]
    fn test_constant_shape() {
        let c = Expr::Constant(ConstantData {
            id: ExprId::new(),
            value: Array::from_vec(vec![1.0, 2.0, 3.0]),
        });
        assert_eq!(c.shape(), Shape::matrix(3, 1));
        assert!(c.is_constant());
    }

    #[test]
    fn test_sum_axis_shape() {
        let x = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        });

        assert_eq!(
            Expr::Sum(Arc::new(x.clone()), Some(0)).shape(),
            Shape::vector(3)
        );
        assert_eq!(Expr::Sum(Arc::new(x), Some(1)).shape(), Shape::vector(2));
    }

    #[test]
    #[should_panic(expected = "axis 2 out of bounds for shape (2, 3)")]
    fn test_sum_axis_invalid_direct_expr_shape_panics() {
        let x = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        });

        let _ = Expr::Sum(Arc::new(x), Some(2)).shape();
    }

    #[test]
    #[should_panic(expected = "vstack requires matching column counts")]
    fn test_vstack_mismatched_columns_direct_expr_shape_panics() {
        let x = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        });
        let y = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::matrix(3, 2),
            name: None,
            nonneg: false,
            nonpos: false,
        });

        let _ = Expr::VStack(vec![Arc::new(x), Arc::new(y)]).shape();
    }

    #[test]
    #[should_panic(expected = "hstack requires matching row counts")]
    fn test_hstack_mismatched_rows_direct_expr_shape_panics() {
        let x = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        });
        let y = Expr::Variable(VariableData {
            id: ExprId::new(),
            shape: Shape::matrix(3, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        });

        let _ = Expr::HStack(vec![Arc::new(x), Arc::new(y)]).shape();
    }
}
