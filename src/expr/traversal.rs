/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Expression traversal shared by expression and problem queries.

use super::{Expr, ExprKind};

impl Expr {
    /// Call `on_node` on each expression before visiting its children from left to right.
    ///
    /// Shared subexpressions and clones with the same ID are visited repeatedly
    /// so callers can observe all occurrence-specific metadata.
    pub(crate) fn visit(&self, on_node: &mut impl FnMut(&Expr)) {
        self.visit_if(&mut |node| {
            on_node(node);
            true
        });
    }

    /// Visit each node in preorder, skipping its children when the callback returns false.
    pub(crate) fn visit_if(&self, descend: &mut impl FnMut(&Expr) -> bool) {
        let mut pending = vec![self];
        while let Some(node) = pending.pop() {
            if descend(node) {
                node.kind().for_each_child_rev(|child| pending.push(child));
            }
        }
    }
}

impl ExprKind {
    // Push children in reverse so a stack processes operands from left to right.
    pub(super) fn for_each_child_rev<'a>(&'a self, mut visit: impl FnMut(&'a Expr)) {
        match self {
            ExprKind::Variable(_) | ExprKind::Constant(_) => {}

            ExprKind::Add(a, b)
            | ExprKind::Mul(a, b)
            | ExprKind::MatMul(a, b)
            | ExprKind::QuadForm(a, b)
            | ExprKind::QuadOverLin(a, b) => {
                visit(b);
                visit(a);
            }
            ExprKind::Neg(a)
            | ExprKind::Promote(a, _)
            | ExprKind::Sum(a, _)
            | ExprKind::Reshape(a, _)
            | ExprKind::Index(a, _)
            | ExprKind::Transpose(a)
            | ExprKind::Trace(a)
            | ExprKind::Norm1(a)
            | ExprKind::Norm2(a)
            | ExprKind::NormInf(a)
            | ExprKind::InducedNorm(a, _)
            | ExprKind::Abs(a)
            | ExprKind::Pos(a)
            | ExprKind::NegPart(a)
            | ExprKind::SumSquares(a)
            | ExprKind::Exp(a)
            | ExprKind::Log(a)
            | ExprKind::Entropy(a)
            | ExprKind::Power(a, _)
            | ExprKind::Cumsum(a, _)
            | ExprKind::Diag(a) => {
                visit(a);
            }
            ExprKind::VStack(exprs)
            | ExprKind::HStack(exprs)
            | ExprKind::Maximum(exprs)
            | ExprKind::Minimum(exprs) => {
                for e in exprs.iter().rev() {
                    visit(e);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{promote, sum};
    use crate::expr::{constant, variable};

    #[test]
    fn test_visit_calls_parent_before_children() {
        let expr = sum(&promote(&constant(1.0), 3));
        let mut nodes = Vec::new();
        expr.visit(&mut |node| nodes.push(node.clone()));

        assert!(matches!(
            nodes.iter().map(Expr::kind).collect::<Vec<_>>().as_slice(),
            [
                ExprKind::Sum(..),
                ExprKind::Promote(..),
                ExprKind::Constant(_)
            ]
        ));
    }

    #[test]
    fn test_shared_variable_occurrences_preserve_order_and_metadata() {
        let x = variable(());
        let y = variable(());
        let x_id = x.id();
        let y_id = y.id();
        let shared = &y + &x;
        let expr = Expr::new(ExprKind::Maximum(vec![
            shared.clone(),
            -x.with_variable_data(|v| v.nonneg = true),
            constant(0.0),
            x.with_variable_data(|v| v.nonpos = true),
            shared,
        ]));

        let mut occurrences = Vec::new();
        expr.visit(&mut |node| {
            if let ExprKind::Variable(variable) = node.kind() {
                occurrences.push((node.id(), variable.nonneg, variable.nonpos));
            }
        });

        assert_eq!(
            occurrences,
            vec![
                (y_id, false, false),
                (x_id, false, false),
                (x_id, true, false),
                (x_id, false, true),
                (y_id, false, false),
                (x_id, false, false),
            ]
        );
        assert_eq!(expr.variables(), vec![x_id, y_id]);
    }
}
