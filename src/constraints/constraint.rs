/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Constraint types for optimization problems.
//!
//! Each constraint maps to a cone in the solver.
//! - `Zero` represents an equality `A x + b = 0`.
//! - `Nonnegative` represents an inequality `A x + b >= 0`.
//! - `SecondOrder` represents `||x||_2 <= t`.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Array, CvxError, Expr, ExprId, Result, Solution};

/// The identity of a constraint or one occurrence of a repeated constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConstraintId(u64);

impl ConstraintId {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// A constraint created with [`Expr::eq`], [`Expr::le`], [`Expr::ge`], or
/// [`Constraint::soc`].
#[derive(Debug, Clone)]
pub struct Constraint {
    id: ConstraintId,
    kind: ConstraintKind,
}

#[derive(Debug, Clone)]
pub(crate) enum ConstraintKind {
    Zero(Expr),
    Nonnegative(Expr),
    SecondOrder { t: Expr, x: Expr },
}

impl Constraint {
    fn new(kind: ConstraintKind) -> Self {
        Self {
            id: ConstraintId::new(),
            kind,
        }
    }

    /// Create a second-order cone constraint `||x||_2 <= t` with scalar `t`.
    pub fn soc(t: Expr, x: Expr) -> Self {
        Self::new(ConstraintKind::SecondOrder { t, x })
    }

    /// The identity used by [`Solution::dual`].
    ///
    /// Clones share their ID. If the same constraint appears more than once,
    /// each entry in [`Problem::constraints`](crate::Problem::constraints)
    /// receives its own ID.
    pub fn id(&self) -> ConstraintId {
        self.id
    }

    pub(crate) fn kind(&self) -> &ConstraintKind {
        &self.kind
    }

    pub(crate) fn assign_new_id(&mut self) {
        self.id = ConstraintId::new();
    }

    /// Return the dual value of this constraint.
    ///
    /// An error indicates that no dual is available or that this handle
    /// occurs more than once. For repeated constraints, query each entry of
    /// [`Problem::constraints`](crate::Problem::constraints) separately.
    pub fn dual_value<'a>(&self, solution: &'a Solution) -> Result<&'a Array> {
        solution.dual(self.id()).ok_or_else(|| {
            CvxError::InvalidProblem("constraint has no unique dual in this solution".into())
        })
    }

    /// Check if this constraint is DCP-compliant.
    ///
    /// An equality requires an affine expression. An inequality of the form
    /// `f(x) >= 0` requires a concave `f`. A second-order cone constraint
    /// `||x||_2 <= t` requires both `x` and `t` to be affine.
    pub fn is_dcp(&self) -> bool {
        match self.kind() {
            ConstraintKind::Zero(expr) => expr.is_affine(),
            ConstraintKind::Nonnegative(expr) => expr.is_concave(),
            ConstraintKind::SecondOrder { t, x } => t.is_affine() && x.is_affine(),
        }
    }

    /// Get all expressions in this constraint.
    pub(crate) fn expressions(&self) -> Vec<&Expr> {
        match self.kind() {
            ConstraintKind::Zero(e) => vec![e],
            ConstraintKind::Nonnegative(e) => vec![e],
            ConstraintKind::SecondOrder { t, x } => vec![t, x],
        }
    }

    /// Get all variable IDs in this constraint.
    pub fn variables(&self) -> Vec<ExprId> {
        let mut vars = Vec::new();
        for expr in self.expressions() {
            vars.extend(expr.variables());
        }
        vars.sort_by_key(|id| id.raw());
        vars.dedup();
        vars
    }
}

impl Expr {
    /// Create the equality constraint `self == rhs` with broadcasting.
    pub fn eq(&self, rhs: impl Into<Expr>) -> Constraint {
        Constraint::new(ConstraintKind::Zero(self - rhs.into()))
    }

    /// Create the inequality constraint `self <= rhs` with broadcasting.
    pub fn le(&self, rhs: impl Into<Expr>) -> Constraint {
        Constraint::new(ConstraintKind::Nonnegative(rhs.into() - self))
    }

    /// Create the inequality constraint `self >= rhs` with broadcasting.
    pub fn ge(&self, rhs: impl Into<Expr>) -> Constraint {
        Constraint::new(ConstraintKind::Nonnegative(self - rhs.into()))
    }
}

/// Macro for creating constraints with operator syntax.
///
/// # Examples
///
/// ```
/// use cvxrust::prelude::*;
///
/// let x = variable(5);
/// let c1 = constraint!(x >= 1.0);
/// let c2 = constraint!(x <= 10.0);
/// let c3 = constraint!(x == 5.0);
/// ```
#[macro_export]
macro_rules! constraint {
    ($lhs:tt >= $rhs:expr) => {
        $crate::Expr::ge(&$lhs, $rhs)
    };
    ($lhs:tt <= $rhs:expr) => {
        $crate::Expr::le(&$lhs, $rhs)
    };
    ($lhs:tt == $rhs:expr) => {
        $crate::Expr::eq(&$lhs, $rhs)
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{constant, variable};

    #[test]
    fn test_equality_constraint() {
        let x = variable(5);
        let c = constant(1.0);
        let constr = x.eq(c);

        assert!(constr.is_dcp());
        assert!(matches!(constr.kind(), ConstraintKind::Zero(_)));
    }

    #[test]
    fn test_inequality_constraint() {
        let x = variable(5);
        let c = constant(0.0);
        let constr = x.ge(c);

        assert!(constr.is_dcp());
        assert!(matches!(constr.kind(), ConstraintKind::Nonnegative(_)));
    }

    #[test]
    fn test_soc_constraint() {
        let t = variable(());
        let x = variable(5);
        let constr = Constraint::soc(t, x);

        assert!(constr.is_dcp());
    }

    #[test]
    fn test_non_dcp_constraint() {
        let x = variable(5);
        // norm(x) >= 1 is NOT DCP (convex >= constant)
        let norm_x = crate::norm2(&x);
        let c = constant(1.0);
        let constr = norm_x.ge(c);

        // norm_x is convex, so norm_x - 1 is convex, not concave
        assert!(!constr.is_dcp());
    }

    #[test]
    fn test_constraint_methods() {
        let x = variable(5);

        let eq_constr = x.eq(1.0);
        assert!(eq_constr.is_dcp());

        let le_constr = x.le(2.0);
        assert!(le_constr.is_dcp());

        let ge_constr = x.ge(0.0);
        assert!(ge_constr.is_dcp());
    }

    #[test]
    fn test_broadcasting_scalar_to_vector() {
        // Test that x >= 0.0 broadcasts 0.0 to match x's shape
        let x = variable(5);
        let constr = x.ge(0.0);
        assert!(constr.is_dcp());

        assert!(matches!(constr.kind(), ConstraintKind::Nonnegative(_)));
    }

    #[test]
    fn test_broadcasting_with_macro() {
        let x = variable(3);

        // Test >= with broadcasting
        let c1 = constraint!(x >= 0.0);
        assert!(c1.is_dcp());

        // Test <= with broadcasting
        let c2 = constraint!(x <= 10.0);
        assert!(c2.is_dcp());

        // Test == with broadcasting
        let c3 = constraint!(x == 5.0);
        assert!(c3.is_dcp());
    }

    #[test]
    fn test_no_broadcasting_when_shapes_match() {
        use crate::expr::zeros;

        // When shapes already match, no broadcasting needed
        let x = variable(4);
        let z = zeros(4);
        let constr = x.ge(z);
        assert!(constr.is_dcp());
    }

    #[test]
    fn test_new_short_methods() {
        let x = variable(5);

        // Test new .ge(), .le(), .eq() methods with scalar auto-conversion
        let c1 = x.ge(1.0);
        assert!(c1.is_dcp());

        let x2 = variable(5);
        let c2 = x2.le(10.0);
        assert!(c2.is_dcp());

        let x3 = variable(5);
        let c3 = x3.eq(5.0);
        assert!(c3.is_dcp());
    }
}
