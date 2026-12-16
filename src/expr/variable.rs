/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Variable creation with builder pattern.

use super::expression::{Expr, ExprKind, VariableData};
use super::shape::Shape;

/// Build a named or sign-constrained variable.
///
/// ```
/// use cvxrust::VariableBuilder;
/// let x = VariableBuilder::new(5).name("x").nonneg().build();
/// assert!(x.is_variable());
/// ```
pub struct VariableBuilder {
    shape: Shape,
    name: Option<String>,
    nonneg: bool,
    nonpos: bool,
}

impl VariableBuilder {
    /// Create a new variable builder with the given shape.
    pub fn new(shape: impl Into<Shape>) -> Self {
        Self {
            shape: shape.into(),
            name: None,
            nonneg: false,
            nonpos: false,
        }
    }

    /// Set the name of the variable.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Constrain the variable to be non-negative (`x >= 0`).
    /// Replaces any previous non-positive declaration on this builder.
    pub fn nonneg(mut self) -> Self {
        self.nonneg = true;
        self.nonpos = false; // Setting a sign replaces the previous declaration.
        self
    }

    /// Constrain the variable to be non-positive (`x <= 0`).
    /// Replaces any previous non-negative declaration on this builder.
    pub fn nonpos(mut self) -> Self {
        self.nonpos = true;
        self.nonneg = false; // Setting a sign replaces the previous declaration.
        self
    }

    /// Build the variable expression.
    pub fn build(self) -> Expr {
        Expr::new(ExprKind::Variable(VariableData {
            shape: self.shape,
            name: self.name,
            nonneg: self.nonneg,
            nonpos: self.nonpos,
        }))
    }
}

/// Create a variable with the given shape.
///
/// # Examples
///
/// ```
/// use cvxrust::variable;
///
/// // Scalar variable
/// let x = variable(());
///
/// // Vector variable
/// let y = variable(5);
///
/// // Matrix variable
/// let z = variable((3, 4));
/// ```
pub fn variable(shape: impl Into<Shape>) -> Expr {
    VariableBuilder::new(shape).build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_variable_builder() {
        let x = VariableBuilder::new(5).name("x").nonneg().build();

        if let ExprKind::Variable(v) = x.kind() {
            assert_eq!(v.shape, Shape::vector(5));
            assert_eq!(v.name, Some("x".to_string()));
            assert!(v.nonneg);
            assert!(!v.nonpos);
        } else {
            panic!("Expected Variable");
        }
    }

    #[test]
    fn test_variable_function() {
        let x = variable((3, 4));
        assert_eq!(x.shape(), Shape::matrix(3, 4));
    }

    #[test]
    fn test_sign_replacement() {
        let x = VariableBuilder::new(5).nonpos().nonneg().name("x").build();
        if let ExprKind::Variable(v) = x.kind() {
            assert!(v.nonneg);
            assert!(!v.nonpos);
            assert_eq!(v.name, Some("x".to_string()));
        } else {
            panic!("Expected Variable");
        }
    }

    #[test]
    fn test_variable_shapes() {
        assert_eq!(variable(()).shape(), Shape::scalar());
        assert_eq!(variable(5).shape(), Shape::vector(5));
        assert_eq!(variable((3, 4)).shape(), Shape::matrix(3, 4));
    }
}
