/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Problem definition and solving API.
//!
//! The `Problem` struct represents an optimization problem with:
//! - An objective (minimize or maximize)
//! - A set of constraints
//!
//! Use the builder pattern to construct problems:
//! ```ignore
//! let solution = Problem::minimize(objective)
//!     .subject_to([constraint1, constraint2])
//!     .solve()?;
//! ```

use std::sync::Arc;

use crate::canon::constraints::canonicalize_constraint;
use crate::canon::{ConeConstraint, LinExpr, VariableDomains, canonicalize};
use crate::constraints::Constraint;
use crate::error::{CvxError, Result};
use crate::expr::{Expr, ExprId, Shape};
use crate::solver::{Settings, Solution, SolveStatus, solve, stuff_problem};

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
    /// The objective to optimize.
    pub objective: Objective,
    /// The constraints.
    pub constraints: Vec<Constraint>,
}

type VariableShapes = std::collections::HashMap<ExprId, Shape>;

fn sorted_variables(shapes: VariableShapes) -> Vec<(ExprId, Shape)> {
    let mut variables: Vec<_> = shapes.into_iter().collect();
    variables.sort_by_key(|(id, _)| id.raw());
    variables
}

fn check_and_collect_shapes(expr: &Expr, shapes: &mut VariableShapes) -> Result<()> {
    let mut validation = Ok(());
    let mut indices = Vec::new();
    expr.visit(&mut |node| {
        if validation.is_err() {
            return;
        }
        validation = match node {
            Expr::Variable(v) => validate_shape(&v.shape, shapes.insert(v.id, v.shape.clone())),
            Expr::Promote(_, shape) | Expr::Reshape(_, shape) => shape.validate_rank(),
            Expr::Index(source, spec) => {
                indices.push((source, spec));
                Ok(())
            }
            _ => Ok(()),
        };
    });
    validation?;
    // Validate inner selectors before computing the shapes of outer selections.
    for (source, spec) in indices.into_iter().rev() {
        spec.validate_for(&source.shape())?;
    }
    Ok(())
}

fn validate_shape(shape: &Shape, previous: Option<Shape>) -> Result<()> {
    shape.validate_rank()?;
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
    pub fn minimize(expr: Expr) -> ProblemBuilder {
        ProblemBuilder {
            objective: Objective::Minimize(expr),
            constraints: Vec::new(),
        }
    }

    /// Create a maximization problem.
    pub fn maximize(expr: Expr) -> ProblemBuilder {
        ProblemBuilder {
            objective: Objective::Maximize(expr),
            constraints: Vec::new(),
        }
    }

    /// Check if this problem is DCP-compliant.
    ///
    /// A problem is DCP if:
    /// - Minimize: objective is convex
    /// - Maximize: objective is concave
    /// - All constraints are DCP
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
                if let Expr::Variable(v) = node {
                    shapes.insert(v.id, v.shape.clone());
                }
            });
        }
        sorted_variables(shapes)
    }

    /// Solve the problem with default settings.
    ///
    /// See [`Self::solve_with`] for outcome and variable sign handling.
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> cvxrust::Result<()> {
    /// let x = variable(());
    /// let solution = Problem::minimize(x.clone()).constraint(x.ge(1.0)).solve()?;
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
    /// reason. Expressions must be scalars, vectors, or matrices. Occurrences of
    /// the same variable ID must have matching row and column counts. The
    /// objective must contain exactly one entry. Validation, solver, and
    /// objective evaluation errors return `Err`.
    ///
    /// With a returned iterate, [`Solution::value`] contains the original objective
    /// evaluated there, including any `NaN` or infinity produced by evaluation.
    ///
    /// Sign declarations on variables referenced by the objective or constraints
    /// are enforced elementwise. Clones with the same variable ID contribute all
    /// their declared bounds: an unrestricted clone does not remove a bound, and
    /// opposite signs require the variable to be zero. Unused clones have no effect.
    /// Bound tracking is independent for each solve.
    pub fn solve_with(&self, settings: Settings) -> Result<Solution> {
        let mut shapes = VariableShapes::new();
        let objective = self.objective.expr();
        check_and_collect_shapes(objective, &mut shapes)?;
        if objective.shape().dims().iter().any(|&dim| dim != 1) {
            return Err(CvxError::InvalidProblem(
                "Objective must contain exactly one entry".into(),
            ));
        }

        for expr in self.constraint_expressions() {
            check_and_collect_shapes(expr, &mut shapes)?;
        }
        let mut all_vars = sorted_variables(shapes);

        // Check DCP compliance
        if !self.is_dcp() {
            return Err(CvxError::NotDcp(self.dcp_violation_message()));
        }

        // Convert maximize to minimize
        let obj_expr = match &self.objective {
            Objective::Minimize(e) => e.clone(),
            Objective::Maximize(e) => Expr::Neg(Arc::new(e.clone())),
        };

        // Canonicalize objective
        let mut domains = VariableDomains::default();
        let obj_canon = canonicalize(&obj_expr, true, &mut domains);
        let obj_quad = obj_canon.expr.into_quadratic();

        // Add auxiliary variables from objective canonicalization
        all_vars.extend(obj_canon.aux_vars);

        // Canonicalize constraints
        let mut all_cone_constraints: Vec<ConeConstraint> = obj_canon.constraints;
        let mut constraint_indices = Vec::with_capacity(self.constraints.len());

        for constraint in &self.constraints {
            let canon_result = canonicalize_constraint(constraint, &mut domains);
            // The first cone represents the user constraint; the rest are auxiliary.
            constraint_indices.push(all_cone_constraints.len());
            // Add the cone constraints
            all_cone_constraints.extend(canon_result.cone_constraints);
            // Add auxiliary variables from constraint canonicalization
            all_vars.extend(canon_result.aux_vars);
        }

        // Clarabel requires at least one variable. A fixed auxiliary scalar keeps
        // constant objectives and cone feasibility checks in the same solve path.
        let fixed_var = if all_vars.iter().all(|(_, shape)| shape.size() == 0) {
            let id = ExprId::new();
            let shape = Shape::scalar();
            all_vars.push((id, shape.clone()));
            all_cone_constraints.push(ConeConstraint::Zero {
                a: LinExpr::variable(id, shape),
            });
            Some(id)
        } else {
            None
        };

        // Stuff the problem
        let stuffed = stuff_problem(&obj_quad, &all_cone_constraints, &all_vars);

        // Solve
        let mut solution = solve(&stuffed, &settings);
        if let (Some(id), Some(primal)) = (fixed_var, solution.primal.as_mut()) {
            primal.remove(&id);
        }
        solution.constraint_rows = Some(
            constraint_indices
                .into_iter()
                .map(|idx| stuffed.constraint_rows[idx].clone())
                .collect(),
        );

        finish_solution(solution, &self.objective)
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

/// Evaluate the original objective and distinguish outcomes from solver failures.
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
        SolveStatus::NumericalError => Err(CvxError::NumericalError(
            "Solver encountered numerical difficulties (NumericalError)".into(),
        )),
        SolveStatus::InsufficientProgress => Err(CvxError::SolverError(
            "Solver terminated due to insufficient progress (InsufficientProgress)".into(),
        )),
        SolveStatus::CallbackTerminated => Err(CvxError::SolverError(
            "Solver terminated by a callback (CallbackTerminated)".into(),
        )),
        SolveStatus::Unsolved => Err(CvxError::SolverError(
            "Solver has not run (Unsolved)".into(),
        )),
        SolveStatus::Unknown => Err(CvxError::SolverError("Unknown solver status".into())),
    }
}

/// Builder for constructing problems.
#[derive(Debug, Clone)]
pub struct ProblemBuilder {
    objective: Objective,
    constraints: Vec<Constraint>,
}

impl ProblemBuilder {
    /// Add constraints to the problem.
    pub fn subject_to(mut self, constraints: impl IntoIterator<Item = Constraint>) -> Self {
        self.constraints.extend(constraints);
        self
    }

    /// Add a single constraint.
    pub fn constraint(mut self, c: Constraint) -> Self {
        self.constraints.push(c);
        self
    }

    /// Build the problem.
    pub fn build(self) -> Problem {
        Problem {
            objective: self.objective,
            constraints: self.constraints,
        }
    }

    /// Build and solve with default settings; see [`Problem::solve`].
    pub fn solve(self) -> Result<Solution> {
        self.build().solve()
    }

    /// Build and solve with custom settings; see [`Problem::solve_with`].
    pub fn solve_with(self, settings: Settings) -> Result<Solution> {
        self.build().solve_with(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{log, norm2, sum};
    use crate::constraints::ConstraintExt;
    use crate::expr::{Array, VariableData, constant, constant_vec, variable};
    use crate::solver::SolveStatus;

    fn solution_fixture(status: SolveStatus, value: Option<f64>) -> Solution {
        Solution {
            status,
            value,
            primal: None,
            dual: None,
            constraint_rows: Some(Vec::new()),
            solve_time: 0.25,
            iterations: 7,
        }
    }

    #[test]
    fn test_finish_solution_preserves_infinite_outcomes() {
        for (status, value) in [
            (SolveStatus::Infeasible, f64::INFINITY),
            (SolveStatus::InfeasibleInaccurate, f64::INFINITY),
            (SolveStatus::Unbounded, f64::NEG_INFINITY),
            (SolveStatus::UnboundedInaccurate, f64::NEG_INFINITY),
        ] {
            for negate in [false, true] {
                let objective = if negate {
                    Objective::Maximize(variable(()))
                } else {
                    Objective::Minimize(variable(()))
                };
                let result =
                    finish_solution(solution_fixture(status, Some(value)), &objective).unwrap();
                assert_eq!(result.status, status);
                let expected = if negate { -value } else { value };
                assert_eq!(result.value, Some(expected));
                assert!(result.primal.is_none());
                assert!(result.dual.is_none());
                assert_eq!(result.iterations, 7);
                assert!((result.solve_time - 0.25).abs() < 1e-12);
                assert_eq!(result.constraint_rows, Some(Vec::new()));
            }
        }
    }

    #[test]
    fn test_finish_solution_evaluates_original_objective() -> Result<()> {
        let x = variable(());
        let id = x.variable_id().unwrap();
        for status in [
            SolveStatus::Optimal,
            SolveStatus::OptimalInaccurate,
            SolveStatus::MaxIterations,
            SolveStatus::MaxTime,
        ] {
            for (objective, expected) in [
                (
                    Objective::Minimize(norm2(&(&x - constant(4.0))) + constant(7.0)),
                    8.0,
                ),
                (
                    Objective::Maximize(-norm2(&(&x - constant(4.0))) + constant(7.0)),
                    6.0,
                ),
            ] {
                let mut solution = solution_fixture(status, Some(99.0));
                solution.primal = Some([(id, Array::Scalar(3.0))].into());
                solution.dual = Some(vec![0.5, 1.5]);
                solution.constraint_rows = Some(vec![0..1, 1..2]);
                let result = finish_solution(solution, &objective)?;
                assert_eq!(result.status, status);
                assert!((result.value.unwrap() - expected).abs() < 1e-12);
                assert!((x.value(&result)?.as_scalar()? - 3.0).abs() < 1e-12);
                assert!((result.constraint_dual(0).unwrap() - 0.5).abs() < 1e-12);
                assert!((result.constraint_dual(1).unwrap() - 1.5).abs() < 1e-12);
                assert_eq!(result.iterations, 7);
                assert!((result.solve_time - 0.25).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn test_finish_solution_preserves_nonfinite_evaluation() -> Result<()> {
        let x = variable(());
        let id = x.variable_id().unwrap();
        for status in [
            SolveStatus::Optimal,
            SolveStatus::OptimalInaccurate,
            SolveStatus::MaxIterations,
            SolveStatus::MaxTime,
        ] {
            for primal in [0.0, -1.0] {
                for (objective, at_zero) in [
                    (Objective::Minimize(-log(&x)), f64::INFINITY),
                    (Objective::Maximize(log(&x)), f64::NEG_INFINITY),
                ] {
                    let mut solution = solution_fixture(status, Some(99.0));
                    solution.primal = Some([(id, Array::Scalar(primal))].into());
                    let result = finish_solution(solution, &objective)?;
                    assert_eq!(result.status, status);
                    assert!((x.value(&result)?.as_scalar()? - primal).abs() < 1e-12);
                    if primal == 0.0 {
                        assert_eq!(result.value, Some(at_zero));
                    } else {
                        assert!(result.value.unwrap().is_nan());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_finish_solution_propagates_evaluation_errors() {
        let x = variable(());
        let id = x.variable_id().unwrap();
        let objective = Objective::Minimize(x);
        for status in [
            SolveStatus::Optimal,
            SolveStatus::OptimalInaccurate,
            SolveStatus::MaxIterations,
            SolveStatus::MaxTime,
        ] {
            let solution = solution_fixture(status, Some(99.0));
            let expected = objective.expr().value(&solution).unwrap_err();
            let actual = finish_solution(solution, &objective).unwrap_err();
            match (actual, expected) {
                (CvxError::InvalidProblem(actual), CvxError::InvalidProblem(expected)) => {
                    assert_eq!(actual, expected);
                }
                errors => panic!("unexpected evaluation errors: {errors:?}"),
            }

            let mut solution = solution_fixture(status, Some(99.0));
            solution.primal = Some([(id, Array::from_vec(vec![1.0, 2.0]))].into());
            assert!(matches!(
                finish_solution(solution, &objective),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }

    #[test]
    fn test_finish_solution_rejects_non_scalar_objective_value() -> Result<()> {
        let objective = Objective::Minimize(constant_vec(vec![1.0, 2.0]));
        for status in [
            SolveStatus::Optimal,
            SolveStatus::OptimalInaccurate,
            SolveStatus::MaxIterations,
            SolveStatus::MaxTime,
        ] {
            let solution = solution_fixture(status, Some(99.0));
            assert_eq!(objective.expr().value(&solution)?.size(), 2);
            assert!(matches!(
                finish_solution(solution, &objective),
                Err(CvxError::InvalidProblem(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn test_finish_solution_reports_solver_failure_reasons() {
        for status in [
            SolveStatus::NumericalError,
            SolveStatus::InsufficientProgress,
            SolveStatus::CallbackTerminated,
            SolveStatus::Unsolved,
            SolveStatus::Unknown,
        ] {
            let error = finish_solution(
                solution_fixture(status, None),
                &Objective::Minimize(variable(())),
            )
            .unwrap_err();
            let message = match (status, error) {
                (SolveStatus::NumericalError, CvxError::NumericalError(message)) => message,
                (
                    SolveStatus::InsufficientProgress
                    | SolveStatus::CallbackTerminated
                    | SolveStatus::Unsolved
                    | SolveStatus::Unknown,
                    CvxError::SolverError(message),
                ) => message,
                (_, other) => panic!("wrong error category for {status:?}: {other:?}"),
            };
            // The backend termination reason must survive the high-level error.
            assert!(message.contains(&format!("{status:?}")), "{message}");
        }
    }

    #[test]
    fn test_problem_builder() {
        let x = variable(5);
        let problem = Problem::minimize(sum(&x)).build();
        assert!(problem.is_dcp());
    }

    #[test]
    fn test_variable_shapes_retain_last_occurrence_in_problem_order() {
        let Expr::Variable(x) = variable(2) else {
            unreachable!()
        };
        let y = variable(3);
        let x_id = x.id;
        let y_id = y.variable_id().unwrap();
        let with_shape = |shape| Expr::Variable(VariableData { shape, ..x.clone() });
        let objective = Expr::VStack(vec![
            Arc::new(y),
            Arc::new(with_shape(Shape::vector(4))),
            Arc::new(with_shape(Shape::vector(5))),
        ]);
        let mut problem = Problem::minimize(sum(&objective)).build();
        assert_eq!(
            problem.variable_shapes(),
            vec![(x_id, Shape::vector(5)), (y_id, Shape::vector(3))]
        );

        problem
            .constraints
            .push(Constraint::Zero(Arc::new(with_shape(Shape::vector(6)))));
        assert_eq!(
            problem.variable_shapes(),
            vec![(x_id, Shape::vector(6)), (y_id, Shape::vector(3))]
        );

        problem.constraints.push(Constraint::soc(
            with_shape(Shape::scalar()),
            with_shape(Shape::vector(7)),
        ));
        assert_eq!(
            problem.variable_shapes(),
            vec![(x_id, Shape::vector(7)), (y_id, Shape::vector(3))]
        );
        assert_eq!(problem.variables(), vec![x_id, y_id]);
    }

    #[test]
    fn test_minimize_convex_is_dcp() {
        let x = variable(5);
        let problem = Problem::minimize(norm2(&x)).build();
        assert!(problem.is_dcp());
    }

    #[test]
    fn test_maximize_convex_not_dcp() {
        let x = variable(5);
        let problem = Problem::maximize(norm2(&x)).build();
        assert!(!problem.is_dcp());
    }

    #[test]
    fn test_minimize_concave_not_dcp() {
        let x = variable(5);
        let neg_norm = Expr::Neg(Arc::new(norm2(&x)));
        let problem = Problem::minimize(neg_norm).build();
        assert!(!problem.is_dcp());
    }

    #[test]
    fn test_maximize_concave_is_dcp() {
        let x = variable(5);
        let neg_norm = Expr::Neg(Arc::new(norm2(&x)));
        let problem = Problem::maximize(neg_norm).build();
        assert!(problem.is_dcp());
    }

    #[test]
    fn test_problem_with_constraints() {
        let x = variable(5);
        let c = constant(1.0);
        let problem = Problem::minimize(sum(&x)).subject_to([x.ge(c)]).build();
        assert!(problem.is_dcp());
    }

    #[test]
    fn test_solve_simple_lp() {
        // Minimize sum(x) subject to x >= 1
        // Optimal: x = [1, 1, 1, 1, 1], value = 5
        let x = variable(5);
        let one = constant(1.0);
        let result = Problem::minimize(sum(&x))
            .subject_to([x.ge(one)])
            .solve()
            .expect("solve failed");

        assert_eq!(result.status, SolveStatus::Optimal);
        let value = result.value.expect("no value");
        assert!((value - 5.0).abs() < 1e-4, "Expected ~5.0, got {}", value);
    }

    #[test]
    fn test_solve_norm2_minimization() {
        // Minimize ||x||_2 subject to sum(x) = 5
        // Optimal: x = [1, 1, 1, 1, 1], ||x||_2 = sqrt(5)
        let x = variable(5);
        let five = constant(5.0);
        let result = Problem::minimize(norm2(&x))
            .subject_to([sum(&x).eq(five)])
            .solve()
            .expect("solve failed");

        assert_eq!(result.status, SolveStatus::Optimal);
        let value = result.value.expect("no value");
        let expected = (5.0_f64).sqrt();
        assert!(
            (value - expected).abs() < 1e-3,
            "Expected ~{}, got {}",
            expected,
            value
        );
    }
}
