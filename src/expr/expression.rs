/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Core expression types for cvxrust.
//!
//! Expressions form an immutable DAG (directed acyclic graph) using `Arc` for sharing.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::array::Array;
use super::indexing::IndexSpec;
use super::shape::Shape;

/// Unique identifier for expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExprId(u64);

impl ExprId {
    /// Generate a new unique ID.
    pub(crate) fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        ExprId(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Get the raw ID value.
    pub(crate) fn raw(&self) -> u64 {
        self.0
    }
}

/// Data for a variable expression.
#[derive(Debug, Clone)]
pub(crate) struct VariableData {
    /// Shape of the variable.
    pub shape: Shape,
    /// Optional name for display.
    pub name: Option<String>,
    /// Variable is constrained to be non-negative.
    pub nonneg: bool,
    /// Variable is constrained to be non-positive.
    pub nonpos: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ConstantData {
    pub shape: Shape,
    pub value: Array,
}

/// An immutable mathematical expression. Clones share their data and ID.
#[derive(Clone)]
pub struct Expr(Arc<Node>);

struct Node {
    id: ExprId,
    has_variables: bool,
    // Present until the last owner releases the node.
    kind: Option<ExprKind>,
}

impl Node {
    fn detach_children(&mut self, pending: &mut Vec<Expr>) {
        if let Some(kind) = self.kind.take() {
            // Hold each child alive until the parent has released its references.
            kind.for_each_child_rev(|child| pending.push(child.clone()));
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        // Release uniquely owned descendants without recursing down long chains.
        let mut pending = Vec::new();
        self.detach_children(&mut pending);
        while let Some(Expr(child)) = pending.pop() {
            if let Some(mut node) = Arc::into_inner(child) {
                node.detach_children(&mut pending);
            }
        }
    }
}

/// Supported induced matrix norms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InducedNorm {
    /// Maximum absolute column sum.
    One,
    /// Maximum absolute row sum.
    Infinity,
}

#[derive(Debug)]
pub(crate) enum ExprKind {
    // Leaf nodes
    /// A decision variable.
    Variable(VariableData),
    /// A constant value.
    Constant(ConstantData),

    // Affine atoms
    /// Elementwise addition with broadcasting: `a + b`.
    Add(Expr, Expr),
    /// Elementwise negation: `-a`.
    Neg(Expr),
    /// Elementwise multiplication with broadcasting: `a * b`.
    ///
    /// DCP requires a constant operand. Use [`ExprKind::MatMul`] for matrix multiplication.
    Mul(Expr, Expr),
    /// Promote a scalar-like expression to a larger shape.
    Promote(Expr, Shape),
    /// Summation with optional axis.
    Sum(Expr, Option<usize>),
    /// Reshape to new shape.
    Reshape(Expr, Shape),
    /// Indexing/slicing.
    Index(Expr, IndexSpec),
    /// Vertical stack: `[a; b; ...]`.
    VStack(Vec<Expr>),
    /// Horizontal stack: `[a, b, ...]`.
    HStack(Vec<Expr>),
    /// Transpose.
    Transpose(Expr),
    /// Matrix trace.
    Trace(Expr),
    /// Matrix-vector or matrix-matrix multiplication.
    MatMul(Expr, Expr),

    // Nonlinear atoms
    /// L1 norm of all entries.
    Norm1(Expr),
    /// Euclidean norm of all entries.
    Norm2(Expr),
    /// Largest absolute entry.
    NormInf(Expr),
    /// Matrix norm induced by the corresponding vector norm.
    InducedNorm(Expr, InducedNorm),
    /// Absolute value (elementwise).
    Abs(Expr),
    /// Positive part: `max(x, 0)` (elementwise).
    Pos(Expr),
    /// Negative part: `max(-x, 0)` (elementwise).
    NegPart(Expr),
    /// Maximum of expressions.
    Maximum(Vec<Expr>),
    /// Minimum of expressions.
    Minimum(Vec<Expr>),
    /// Quadratic form: `x^T P x`.
    QuadForm(Expr, Expr),
    /// Sum of squares of all entries.
    SumSquares(Expr),
    /// `sum_squares(x) / y` for scalar `y`.
    QuadOverLin(Expr, Expr),
    /// Exponential: `exp(x)` (elementwise).
    Exp(Expr),
    /// Natural logarithm: `log(x)` (elementwise).
    Log(Expr),
    /// Entropy: `-x * log(x)` (elementwise).
    Entropy(Expr),
    /// Power: `x^p` (elementwise).
    Power(Expr, f64),

    // Additional affine atoms
    /// Cumulative sum preserving shape: `None` or `Some(0)` accumulates down
    /// each matrix column, and `Some(1)` accumulates across each row.
    Cumsum(Expr, Option<usize>),
    /// Diagonal matrix from vector (or diagonal of matrix).
    Diag(Expr),
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ExprKind::*;

        // Show immediate operands by ID. Expanding shared subexpressions can
        // print the same tree many times and overflow the stack on long chains.
        let ids = |args: &[Expr]| args.iter().map(Expr::id).collect::<Vec<_>>();
        let mut node = f.debug_struct("Expr");
        node.field("id", &self.id());
        match self.kind() {
            Variable(v) => node.field("variable", v),
            Constant(c) => node.field("constant", c),
            Add(a, b) => node.field("add", &(a.id(), b.id())),
            Neg(a) => node.field("neg", &a.id()),
            Mul(a, b) => node.field("mul", &(a.id(), b.id())),
            Promote(a, shape) => node.field("promote", &(a.id(), shape)),
            Sum(a, axis) => node.field("sum", &(a.id(), axis)),
            Reshape(a, shape) => node.field("reshape", &(a.id(), shape)),
            Index(a, spec) => node.field("index", &(a.id(), spec)),
            VStack(args) => node.field("vstack", &ids(args)),
            HStack(args) => node.field("hstack", &ids(args)),
            Transpose(a) => node.field("transpose", &a.id()),
            Trace(a) => node.field("trace", &a.id()),
            MatMul(a, b) => node.field("matmul", &(a.id(), b.id())),
            Norm1(a) => node.field("norm1", &a.id()),
            Norm2(a) => node.field("norm2", &a.id()),
            NormInf(a) => node.field("norm_inf", &a.id()),
            InducedNorm(a, order) => node.field("induced_norm", &(a.id(), order)),
            Abs(a) => node.field("abs", &a.id()),
            Pos(a) => node.field("pos", &a.id()),
            NegPart(a) => node.field("neg_part", &a.id()),
            Maximum(args) => node.field("maximum", &ids(args)),
            Minimum(args) => node.field("minimum", &ids(args)),
            QuadForm(x, p) => node.field("quad_form", &(x.id(), p.id())),
            SumSquares(a) => node.field("sum_squares", &a.id()),
            QuadOverLin(x, y) => node.field("quad_over_lin", &(x.id(), y.id())),
            Exp(a) => node.field("exp", &a.id()),
            Log(a) => node.field("log", &a.id()),
            Entropy(a) => node.field("entropy", &a.id()),
            Power(a, p) => node.field("power", &(a.id(), p)),
            Cumsum(a, axis) => node.field("cumsum", &(a.id(), axis)),
            Diag(a) => node.field("diag", &a.id()),
        }
        .finish()
    }
}

impl Expr {
    pub(crate) fn new(kind: ExprKind) -> Self {
        // Derive this once from immediate operands. Scanning every occurrence
        // of a shared subtree can take exponential time.
        let mut has_variables = matches!(kind, ExprKind::Variable(_));
        kind.for_each_child_rev(|child| has_variables |= child.has_variables());
        Self(Arc::new(Node {
            id: ExprId::new(),
            has_variables,
            kind: Some(kind),
        }))
    }

    pub(super) fn has_variables(&self) -> bool {
        self.0.has_variables
    }

    pub(crate) fn kind(&self) -> &ExprKind {
        self.0.kind.as_ref().expect("a live node has a kind")
    }

    /// The identity of this expression, shared by all its clones.
    ///
    /// Only decision variables have a stored primal value.
    pub fn id(&self) -> ExprId {
        self.0.id
    }

    #[cfg(test)]
    pub(crate) fn with_variable_data(&self, edit: impl FnOnce(&mut VariableData)) -> Self {
        let ExprKind::Variable(v) = self.kind() else {
            panic!("expected variable")
        };
        let mut data = v.clone();
        edit(&mut data);
        Self(Arc::new(Node {
            id: self.id(),
            has_variables: true,
            kind: Some(ExprKind::Variable(data)),
        }))
    }

    /// Get the shape of the expression.
    pub fn shape(&self) -> Shape {
        self.try_shape().unwrap_or_else(|error| panic!("{error}"))
    }

    // Only descend into operands needed for the output shape. Store unfinished
    // operations on the heap so a long sum does not consume a frame per term.
    pub(crate) fn try_shape(&self) -> crate::Result<Shape> {
        self.infer_shape(Shape::try_matmul)
    }

    // Validate nested products before allocating either operand. Inspecting
    // dimensions and constructing constraints do not require dense storage.
    pub(super) fn try_evaluation_shape(&self) -> crate::Result<Shape> {
        self.infer_shape(Shape::try_dense_matmul)
    }

    fn infer_shape(
        &self,
        matmul: fn(&Shape, &Shape) -> crate::Result<Shape>,
    ) -> crate::Result<Shape> {
        type Combine = fn(&Shape, &Shape) -> crate::Result<Shape>;
        enum Pending<'a> {
            Remember(ExprId),
            Right(&'a Expr, Combine),
            Combine(Shape, Combine),
            Sum(usize),
            Index(&'a IndexSpec),
            Transpose,
            Diag,
            Matrix,
        }

        // Memoize shared subexpressions within this query. A dimension lookup
        // must never bypass the storage checks of a later evaluation.
        let mut shared = HashMap::<ExprId, Shape>::new();
        let mut pending = Vec::new();
        let mut expr = self;
        'visit: loop {
            let mut shape = if let Some(shape) = shared.get(&expr.id()) {
                shape.clone()
            } else {
                if Arc::strong_count(&expr.0) > 1 && !expr.is_variable() && !expr.is_constant() {
                    pending.push(Pending::Remember(expr.id()));
                }
                match expr.kind() {
                    ExprKind::Variable(v) => v.shape.clone(),
                    ExprKind::Constant(c) => c.shape.clone(),
                    ExprKind::Promote(_, shape) | ExprKind::Reshape(_, shape) => shape.clone(),
                    ExprKind::Sum(_, None)
                    | ExprKind::Trace(_)
                    | ExprKind::Norm1(_)
                    | ExprKind::Norm2(_)
                    | ExprKind::NormInf(_)
                    | ExprKind::InducedNorm(..)
                    | ExprKind::QuadForm(_, _)
                    | ExprKind::SumSquares(_)
                    | ExprKind::QuadOverLin(_, _) => Shape::scalar(),
                    ExprKind::Neg(a)
                    | ExprKind::Abs(a)
                    | ExprKind::Pos(a)
                    | ExprKind::NegPart(a)
                    | ExprKind::Exp(a)
                    | ExprKind::Log(a)
                    | ExprKind::Entropy(a)
                    | ExprKind::Power(a, _)
                    | ExprKind::Cumsum(a, _) => {
                        expr = a;
                        continue;
                    }
                    ExprKind::Add(a, b) | ExprKind::Mul(a, b) => {
                        pending.push(Pending::Right(b, Shape::try_broadcast));
                        expr = a;
                        continue;
                    }
                    ExprKind::MatMul(a, b) => {
                        pending.push(Pending::Right(b, matmul));
                        expr = a;
                        continue;
                    }
                    ExprKind::Sum(a, Some(axis)) => {
                        pending.push(Pending::Sum(*axis));
                        expr = a;
                        continue;
                    }
                    ExprKind::Index(a, spec) => {
                        pending.push(Pending::Index(spec));
                        expr = a;
                        continue;
                    }
                    ExprKind::Transpose(a) => {
                        pending.push(Pending::Transpose);
                        expr = a;
                        continue;
                    }
                    ExprKind::Diag(a) => {
                        pending.push(Pending::Diag);
                        expr = a;
                        continue;
                    }
                    ExprKind::VStack(exprs)
                    | ExprKind::HStack(exprs)
                    | ExprKind::Maximum(exprs)
                    | ExprKind::Minimum(exprs) => {
                        if let Some((first, rest)) = exprs.split_first() {
                            let combine: Combine = match expr.kind() {
                                ExprKind::VStack(_) => Shape::try_vstack,
                                ExprKind::HStack(_) => Shape::try_hstack,
                                _ => Shape::try_broadcast,
                            };
                            pending.extend(rest.iter().rev().map(|e| Pending::Right(e, combine)));
                            if matches!(expr.kind(), ExprKind::VStack(_) | ExprKind::HStack(_)) {
                                pending.push(Pending::Matrix);
                            }
                            expr = first;
                            continue;
                        }
                        Shape::scalar()
                    }
                }
            };
            while let Some(op) = pending.pop() {
                shape = match op {
                    Pending::Remember(id) => {
                        shared.insert(id, shape.clone());
                        shape
                    }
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

    /// Check if this node is a literal constant.
    pub fn is_constant(&self) -> bool {
        matches!(self.kind(), ExprKind::Constant(_))
    }

    /// Check if this expression is a variable.
    pub fn is_variable(&self) -> bool {
        matches!(self.kind(), ExprKind::Variable(_))
    }

    /// Borrow the stored value of a literal constant.
    pub fn constant_value(&self) -> Option<&Array> {
        match self.kind() {
            ExprKind::Constant(c) => Some(&c.value),
            _ => None,
        }
    }

    /// Collect all variables in this expression.
    pub fn variables(&self) -> Vec<ExprId> {
        let mut vars = Vec::new();
        self.visit(&mut |node| {
            if node.is_variable() {
                vars.push(node.id());
            }
        });
        vars.sort_by_key(|id| id.0);
        vars.dedup();
        vars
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
    fn shared_matrix_products_have_linear_shape_traversal() {
        use crate::prelude::{eye, matmul, norm2, variable};

        let product = (0..64).fold(eye(1), |p, _| matmul(&p, &p));
        assert!(norm2(&product).shape().is_scalar());
        let x = variable((1, 1));
        let shape = matmul(&x, &product).try_evaluation_shape().unwrap();
        assert_eq!(shape, Shape::matrix(1, 1));
    }

    #[test]
    fn debug_output_does_not_expand_deep_operands() {
        let x = crate::expr::variable(());
        let expr = (0..20_000).fold(x, |v, _| -v);
        assert!(format!("{expr:?}").len() < 256);
    }

    #[test]
    fn dropping_deep_expressions_preserves_shared_nodes() {
        let x = crate::expr::variable(());
        let shared = (0..20_000).fold(x.clone(), |v, _| -v);
        let weak = Arc::downgrade(&shared.0);
        let pair = &shared + &shared;
        drop(pair);
        assert_eq!(shared.variables(), [x.id()]);
        assert!(shared.shape().is_scalar());
        drop(shared);
        assert!(weak.upgrade().is_none());
        assert_eq!(Arc::strong_count(&x.0), 1);
    }

    #[test]
    fn test_variable_shape() {
        let var = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::vector(5),
            name: Some("x".to_string()),
            nonneg: false,
            nonpos: false,
        }));
        assert_eq!(var.shape(), Shape::vector(5));
        assert!(var.is_variable());
    }

    #[test]
    fn test_constant_shape() {
        let c = Expr::new(ExprKind::Constant(ConstantData {
            shape: Shape::matrix(3, 1),
            value: Array::from(vec![1.0, 2.0, 3.0]),
        }));
        assert_eq!(c.shape(), Shape::matrix(3, 1));
        assert!(c.is_constant());
    }

    #[test]
    fn test_sum_axis_shape() {
        let x = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        }));

        assert_eq!(
            Expr::new(ExprKind::Sum(x.clone(), Some(0))).shape(),
            Shape::vector(3)
        );
        assert_eq!(
            Expr::new(ExprKind::Sum(x, Some(1))).shape(),
            Shape::vector(2)
        );
    }

    #[test]
    #[should_panic(expected = "axis 2 out of bounds for shape (2, 3)")]
    fn test_sum_axis_invalid_direct_expr_shape_panics() {
        let x = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        }));

        let _ = Expr::new(ExprKind::Sum(x, Some(2))).shape();
    }

    #[test]
    #[should_panic(expected = "vstack requires matching column counts")]
    fn test_vstack_mismatched_columns_direct_expr_shape_panics() {
        let x = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        }));
        let y = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::matrix(3, 2),
            name: None,
            nonneg: false,
            nonpos: false,
        }));

        let _ = Expr::new(ExprKind::VStack(vec![x, y])).shape();
    }

    #[test]
    #[should_panic(expected = "hstack requires matching row counts")]
    fn test_hstack_mismatched_rows_direct_expr_shape_panics() {
        let x = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::matrix(2, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        }));
        let y = Expr::new(ExprKind::Variable(VariableData {
            shape: Shape::matrix(3, 3),
            name: None,
            nonneg: false,
            nonpos: false,
        }));

        let _ = Expr::new(ExprKind::HStack(vec![x, y])).shape();
    }
}
