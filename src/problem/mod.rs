/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Modeling, validation, and compilation of optimization problems.

mod compiled;

#[cfg(test)]
pub(crate) mod tests;

use std::collections::HashMap;

use crate::constraints::{Constraint, ConstraintId, ConstraintKind};
use crate::error::{CvxError, Result};
use crate::expr::eval::{evaluate_constant, sparse_reduction_input};
use crate::expr::{Expr, ExprId, ExprKind, Shape};
use crate::solver::{Settings, Solution, SolveStatus};

pub use crate::solver::Cone;
pub use compiled::CompiledProblem;

/// Objective type for optimization problems.
#[derive(Debug, Clone)]
pub enum Objective {
    /// Minimize the expression.
    Minimize(Expr),
    /// Maximize the expression (internally converted to minimization).
    Maximize(Expr),
}

impl Objective {
    /// Get the expression being optimized.
    pub fn expr(&self) -> &Expr {
        match self {
            Objective::Minimize(e) | Objective::Maximize(e) => e,
        }
    }

    /// Check if this is a minimization.
    pub fn is_minimize(&self) -> bool {
        matches!(self, Objective::Minimize(_))
    }
}

/// An optimization problem.
#[derive(Debug, Clone)]
pub struct Problem {
    objective: Objective,
    constraints: Vec<Constraint>,
    // A repeated handle has no unique position, even across subject_to calls.
    positions: HashMap<ConstraintId, Option<usize>>,
}

type VariableShapes = HashMap<ExprId, Shape>;

#[derive(Default)]
struct ModelData {
    shapes: VariableShapes,
    positive_denominators: HashMap<ExprId, Expr>,
}

fn sorted_variables(shapes: VariableShapes) -> Vec<(ExprId, Shape)> {
    let mut variables: Vec<_> = shapes.into_iter().collect();
    variables.sort_by_key(|(id, _)| id.raw());
    variables
}

fn validate_expression(expr: &Expr, model: &mut ModelData) -> Result<()> {
    let mut pending = vec![(expr, false)];
    let mut required_folds = Vec::new();
    while let Some((node, inside_fold)) = pending.pop() {
        match node.kind() {
            ExprKind::Variable(v) => {
                validate_variable_shape(&v.shape, model.shapes.insert(node.id(), v.shape.clone()))?;
            }
            ExprKind::Constant(c) => c.shape.validate_storage()?,
            ExprKind::MatMul(a, b) => validate_matmul(a, b)?,
            ExprKind::QuadOverLin(_, y) => {
                validate_scalar(y, "quad_over_lin denominator")?;
                // Capture the original expression before constant folding can
                // replace the entire ratio or correct a nearly semidefinite form.
                if !y.is_constant() {
                    model
                        .positive_denominators
                        .entry(y.id())
                        .or_insert_with(|| y.clone());
                }
            }
            ExprKind::Promote(_, shape) | ExprKind::Reshape(_, shape) => {
                shape.validate_storage()?
            }
            ExprKind::Index(source, spec) => spec.validate_for(&source.try_shape()?)?,
            _ => node.validate_result_storage()?,
        }

        // Sparse reductions read the literal directly. Only the denominator
        // needs a visit, and only an oversized numerator requires proof that
        // the ratio can be folded without building a dense cone.
        if let Some(input) = sparse_reduction_input(node) {
            if let ExprKind::QuadOverLin(_, y) = node.kind() {
                let mut fold = inside_fold;
                if !inside_fold {
                    if let Err(error) = input.shape().validate_storage() {
                        required_folds.push((y, error));
                        fold = true;
                    }
                }
                pending.push((y, fold));
            }
        } else {
            node.kind()
                .for_each_child_rev(|child| pending.push((child, inside_fold)));
        }
    }

    // Validate all nested shapes before folding each outermost denominator.
    for (denominator, storage_error) in required_folds {
        if evaluate_constant(denominator).is_none() {
            return Err(storage_error);
        }
    }
    Ok(())
}

// Check the product before DCP analysis can fold its operands or their domains.
fn validate_matmul(a: &Expr, b: &Expr) -> Result<()> {
    let left = a.try_shape()?;
    let right = b.try_shape()?;
    let shape = left.matmul(&right).ok_or_else(|| {
        CvxError::NotDcp(format!("cannot matrix-multiply shapes {left} and {right}"))
    })?;
    shape.validate_storage()
}

fn validate_scalar(expr: &Expr, name: &str) -> Result<()> {
    if expr.try_shape()?.is_scalar_like() {
        Ok(())
    } else {
        Err(CvxError::InvalidProblem(format!(
            "{name} must contain exactly one entry"
        )))
    }
}

fn validate_variable_shape(shape: &Shape, previous: Option<Shape>) -> Result<()> {
    shape.validate_storage()?;
    if let Some(previous) = previous {
        if (previous.rows(), previous.cols()) != (shape.rows(), shape.cols()) {
            return Err(CvxError::InvalidProblem(format!(
                "Conflicting shapes {previous} and {shape} for the same variable"
            )));
        }
    }
    Ok(())
}

impl Problem {
    /// Create a minimization problem.
    pub fn minimize(expr: Expr) -> Self {
        Self {
            objective: Objective::Minimize(expr),
            constraints: Vec::new(),
            positions: HashMap::new(),
        }
    }

    /// Create a maximization problem.
    pub fn maximize(expr: Expr) -> Self {
        Self {
            objective: Objective::Maximize(expr),
            constraints: Vec::new(),
            positions: HashMap::new(),
        }
    }

    /// Append explicit constraints, preserving their order.
    ///
    /// Repeating a constraint gives each occurrence its own ID, accessible
    /// through [`Self::constraints`].
    pub fn subject_to(mut self, constraints: impl IntoIterator<Item = Constraint>) -> Self {
        for mut constraint in constraints {
            if let Some(position) = self.positions.get_mut(&constraint.id()) {
                // On the second occurrence, replace the first ID as well.
                // Keep both new handles available for later use.
                if let Some(first) = position.take() {
                    let previous = &mut self.constraints[first];
                    previous.assign_new_id();
                    self.positions.insert(previous.id(), Some(first));
                }
                constraint.assign_new_id();
            }
            self.positions
                .insert(constraint.id(), Some(self.constraints.len()));
            self.constraints.push(constraint);
        }
        self
    }

    /// The original objective, including its optimization direction.
    pub fn objective(&self) -> &Objective {
        &self.objective
    }

    /// Explicit constraints in the order they were added.
    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }

    /// Check the DCP rules without compiling the problem.
    ///
    /// Minimization requires a convex objective and maximization requires a
    /// concave objective. All constraints must satisfy the DCP rules.
    /// Use [`Self::compile`] to also check shapes and the resulting numerical data.
    pub fn is_dcp(&self) -> bool {
        let obj_valid = match &self.objective {
            Objective::Minimize(e) => e.is_convex(),
            Objective::Maximize(e) => e.is_concave(),
        };

        obj_valid && self.constraints.iter().all(|c| c.is_dcp())
    }

    /// Get all variable IDs in this problem.
    pub fn variables(&self) -> Vec<ExprId> {
        let mut vars = self.objective.expr().variables();
        for c in &self.constraints {
            vars.extend(c.variables());
        }
        vars.sort_by_key(|id| id.raw());
        vars.dedup();
        vars
    }

    fn constraint_expressions(&self) -> impl Iterator<Item = &Expr> {
        self.constraints.iter().flat_map(Constraint::expressions)
    }

    /// Get all variables with their shapes, retaining the last occurrence of each ID.
    pub fn variable_shapes(&self) -> Vec<(ExprId, Shape)> {
        let mut shapes = VariableShapes::new();
        for expr in std::iter::once(self.objective.expr()).chain(self.constraint_expressions()) {
            expr.visit(&mut |node| {
                if let ExprKind::Variable(v) = node.kind() {
                    shapes.insert(node.id(), v.shape.clone());
                }
            });
        }
        sorted_variables(shapes)
    }

    fn validate_model(&self) -> Result<ModelData> {
        let objective = self.objective.expr();
        validate_scalar(objective, "Objective")?;
        let mut model = ModelData::default();
        validate_expression(objective, &mut model)?;
        for constraint in &self.constraints {
            if let ConstraintKind::SecondOrder { t, .. } = constraint.kind() {
                validate_scalar(t, "Second-order cone bound")?;
            }
            for expr in constraint.expressions() {
                validate_expression(expr, &mut model)?;
            }
        }
        if !self.is_dcp() {
            return Err(CvxError::NotDcp(self.dcp_violation_message()));
        }
        Ok(model)
    }

    /// Validate the model and build a conic minimization problem without solving it.
    ///
    /// The objective must contain one entry. Expressions must be scalars,
    /// vectors, or matrices. All occurrences of a variable must agree on
    /// their row and column counts. Sign declarations become elementwise bounds.
    ///
    /// Inspect the returned [`CompiledProblem`] or solve it repeatedly with
    /// different settings. For a single solve, call [`Self::solve`] directly.
    ///
    /// # Errors
    ///
    /// Returns [`CvxError::NotDcp`] for DCP violations and [`CvxError::InvalidProblem`]
    /// for errors such as a nonscalar objective, nonfinite coefficients, or a
    /// nonfinite objective offset.
    pub fn compile(&self) -> Result<CompiledProblem> {
        CompiledProblem::new(self, self.validate_model()?)
    }

    /// Compile and solve the problem with default settings.
    ///
    /// See [`Self::solve_with`] for outcome handling.
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> cvxrust::Result<()> {
    /// let x = variable(());
    /// let solution = Problem::minimize(x.clone()).subject_to([x.ge(1.0)]).solve()?;
    /// match solution.status {
    ///     SolveStatus::Optimal => println!("Objective: {}", solution.value.unwrap()),
    ///     status => println!("Optimization outcome: {status:?}"),
    /// }
    /// # assert_eq!(solution.status, SolveStatus::Optimal);
    /// # Ok(())
    /// # }
    /// ```
    pub fn solve(&self) -> Result<Solution> {
        self.solve_with(Settings::default())
    }

    /// Solve the problem with custom settings.
    ///
    /// Returns optimal, infeasible, unbounded, and limit outcomes as `Ok`, including
    /// reduced-accuracy outcomes. Inspect [`Solution::status`] for the termination
    /// reason. Validation, solver setup, and objective evaluation errors
    /// return `Err`. A failed solver run returns [`CvxError::SolverTerminated`].
    /// If a reported optimum violates the strict denominator domain of
    /// [`quad_over_lin`](crate::quad_over_lin), this returns [`CvxError::SolverError`].
    ///
    /// [`Solution::value`] contains the original objective evaluated at the
    /// returned iterate, including any `NaN` or infinity produced by evaluation.
    pub fn solve_with(&self, settings: Settings) -> Result<Solution> {
        self.compile()?.solve_with(settings)
    }

    /// Get a message describing why the problem is not DCP.
    fn dcp_violation_message(&self) -> String {
        let mut violations = Vec::new();

        match &self.objective {
            Objective::Minimize(e) if !e.is_convex() => {
                violations.push(format!(
                    "Objective has curvature {:?} but must be convex for minimization",
                    e.curvature()
                ));
            }
            Objective::Maximize(e) if !e.is_concave() => {
                violations.push(format!(
                    "Objective has curvature {:?} but must be concave for maximization",
                    e.curvature()
                ));
            }
            _ => {}
        }

        for (i, c) in self.constraints.iter().enumerate() {
            if !c.is_dcp() {
                violations.push(format!("Constraint {} is not DCP", i));
            }
        }

        if violations.is_empty() {
            "Unknown DCP violation".into()
        } else {
            violations.join("; ")
        }
    }
}

/// Recover the original objective, including its optimization direction.
fn finish_solution(mut solution: Solution, objective: &Objective) -> Result<Solution> {
    match solution.status {
        SolveStatus::Optimal
        | SolveStatus::OptimalInaccurate
        | SolveStatus::MaxIterations
        | SolveStatus::MaxTime => {
            let value = objective
                .expr()
                .value(&solution)?
                .scalar_entry()
                .ok_or_else(|| {
                    CvxError::InvalidProblem(
                        "Objective evaluation must contain exactly one entry".into(),
                    )
                })?;
            solution.value = Some(value);
            Ok(solution)
        }
        SolveStatus::Infeasible
        | SolveStatus::InfeasibleInaccurate
        | SolveStatus::Unbounded
        | SolveStatus::UnboundedInaccurate => {
            if !objective.is_minimize() {
                solution.value = solution.value.map(|value| -value);
            }
            Ok(solution)
        }
    }
}
