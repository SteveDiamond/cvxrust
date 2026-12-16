/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Modeling, validation, and compilation of optimization problems.

mod compiled;

use std::collections::HashMap;

use crate::constraints::{Constraint, ConstraintId, ConstraintKind};
use crate::error::{CvxError, Result};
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

fn sorted_variables(shapes: VariableShapes) -> Vec<(ExprId, Shape)> {
    let mut variables: Vec<_> = shapes.into_iter().collect();
    variables.sort_by_key(|(id, _)| id.raw());
    variables
}

fn check_and_collect_shapes(expr: &Expr, shapes: &mut VariableShapes) -> Result<()> {
    let mut validation = Ok(());
    expr.visit(&mut |node| {
        if validation.is_err() {
            return;
        }
        validation = match node.kind() {
            ExprKind::Variable(v) => {
                validate_shape(&v.shape, shapes.insert(node.id(), v.shape.clone()))
            }
            ExprKind::Constant(c) => validate_shape(&c.shape, None),
            ExprKind::QuadOverLin(_, y) => validate_scalar(y, "quad_over_lin denominator"),
            ExprKind::Promote(_, shape) | ExprKind::Reshape(_, shape) => {
                validate_shape(shape, None)
            }
            ExprKind::Index(source, spec) => source
                .try_shape()
                .and_then(|shape| spec.validate_for(&shape)),
            ExprKind::Sum(_, Some(_))
            | ExprKind::VStack(_)
            | ExprKind::HStack(_)
            | ExprKind::Diag(_) => node
                .try_shape()
                .and_then(|shape| validate_shape(&shape, None)),
            _ => Ok(()),
        };
    });
    validation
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

fn validate_shape(shape: &Shape, previous: Option<Shape>) -> Result<()> {
    shape.validate_rank()?;
    // A reduction of an empty matrix can still need one entry per row or column.
    if shape
        .rows()
        .max(1)
        .checked_mul(shape.cols().max(1))
        .is_none_or(|size| std::alloc::Layout::array::<f64>(size).is_err())
    {
        return Err(CvxError::InvalidProblem(format!(
            "Shape {shape} is too large to represent"
        )));
    }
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
                if let ExprKind::Variable(v) = node.kind() {
                    shapes.insert(node.id(), v.shape.clone());
                }
            });
        }
        sorted_variables(shapes)
    }

    /// Check shapes and disciplined convex programming rules without solving.
    ///
    /// The objective must contain one entry. Expressions must be scalars,
    /// vectors, or matrices. All occurrences of a variable must agree on
    /// their row and column counts.
    pub fn validate(&self) -> Result<()> {
        self.validated_variables().map(|_| ())
    }

    fn validated_variables(&self) -> Result<Vec<(ExprId, Shape)>> {
        let objective = self.objective.expr();
        validate_scalar(objective, "Objective")?;
        let mut shapes = VariableShapes::new();
        check_and_collect_shapes(objective, &mut shapes)?;
        for constraint in &self.constraints {
            if let ConstraintKind::SecondOrder { t, .. } = constraint.kind() {
                validate_scalar(t, "Second-order cone bound")?;
            }
            for expr in constraint.expressions() {
                check_and_collect_shapes(expr, &mut shapes)?;
            }
        }
        if !self.is_dcp() {
            return Err(CvxError::NotDcp(self.dcp_violation_message()));
        }
        Ok(sorted_variables(shapes))
    }

    /// Validate and convert to a conic minimization problem.
    ///
    /// The returned data can be inspected or solved repeatedly with different
    /// settings. Variable sign declarations become elementwise bounds.
    pub fn compile(&self) -> Result<CompiledProblem> {
        CompiledProblem::new(self, self.validated_variables()?)
    }

    /// Solve the problem with default settings.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{log, norm2, sum};
    use crate::expr::{Array, constant, variable};
    use crate::solver::SolveStatus;

    fn solution_fixture(status: SolveStatus, value: Option<f64>) -> Solution {
        Solution {
            status,
            value,
            primal: None,
            dual: Default::default(),
            raw_dual: None,
            compilation: None,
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
                assert!(result.dual.is_empty());
                assert!(result.raw_dual.is_none());
                assert_eq!(result.iterations, 7);
                assert!((result.solve_time - 0.25).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_finish_solution_evaluates_original_objective() -> Result<()> {
        let x = variable(());
        let id = x.id();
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
                let constraints = [x.ge(0.0), x.le(4.0)];
                solution.raw_dual = Some(vec![0.5, 1.5]);
                solution.dual = [
                    (constraints[0].id(), Array::Scalar(0.5)),
                    (constraints[1].id(), Array::Scalar(1.5)),
                ]
                .into();
                let result = finish_solution(solution, &objective)?;
                assert_eq!(result.status, status);
                assert!((result.value.unwrap() - expected).abs() < 1e-12);
                assert!((x.value(&result)?.as_scalar()? - 3.0).abs() < 1e-12);
                assert!(
                    (result.dual(constraints[0].id()).unwrap().as_scalar()? - 0.5).abs() < 1e-12
                );
                assert!(
                    (result.dual(constraints[1].id()).unwrap().as_scalar()? - 1.5).abs() < 1e-12
                );
                assert_eq!(result.raw_dual, Some(vec![0.5, 1.5]));
                assert_eq!(result.iterations, 7);
                assert!((result.solve_time - 0.25).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn test_finish_solution_preserves_nonfinite_evaluation() -> Result<()> {
        let x = variable(());
        let id = x.id();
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
        let id = x.id();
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
            solution.primal = Some([(id, Array::from(vec![1.0, 2.0]))].into());
            assert!(matches!(
                finish_solution(solution, &objective),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }

    #[test]
    fn test_finish_solution_rejects_non_scalar_objective_value() -> Result<()> {
        let objective = Objective::Minimize(constant(vec![1.0, 2.0]));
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
    fn test_problem_without_constraints() {
        let x = variable(5);
        let problem = Problem::minimize(sum(&x));
        assert!(problem.is_dcp());
        assert!(problem.constraints().is_empty());
    }

    #[test]
    fn test_variable_shapes_retain_last_occurrence_in_problem_order() {
        let x = variable(2);
        let y = variable(3);
        let x_id = x.id();
        let y_id = y.id();
        let with_shape = |shape| x.with_variable_data(|v| v.shape = shape);
        let objective = crate::atoms::vstack(vec![
            y,
            with_shape(Shape::vector(4)),
            with_shape(Shape::vector(5)),
        ]);
        let problem = Problem::minimize(sum(&objective));
        assert_eq!(
            problem.variable_shapes(),
            vec![(x_id, Shape::vector(5)), (y_id, Shape::vector(3))]
        );

        let problem = problem.subject_to([with_shape(Shape::vector(6)).eq(0.0)]);
        assert_eq!(
            problem.variable_shapes(),
            vec![(x_id, Shape::vector(6)), (y_id, Shape::vector(3))]
        );

        let problem = problem.subject_to([Constraint::soc(
            with_shape(Shape::scalar()),
            with_shape(Shape::vector(7)),
        )]);
        assert_eq!(
            problem.variable_shapes(),
            vec![(x_id, Shape::vector(7)), (y_id, Shape::vector(3))]
        );
        assert_eq!(problem.variables(), vec![x_id, y_id]);
        assert!(matches!(
            problem.validate(),
            Err(CvxError::InvalidProblem(_))
        ));
    }

    #[test]
    fn test_reductions_reject_unrepresentable_variable_shapes() {
        for x in [
            variable(usize::MAX),
            variable((usize::MAX, 2)),
            crate::sum_axis(&variable((usize::MAX, 0)), 1),
            crate::sum_axis(&variable((0, usize::MAX)), 0),
            crate::diag(&variable(1usize << (usize::BITS / 2))),
        ] {
            let problem = Problem::minimize(sum(&x));
            assert!(matches!(
                problem.validate(),
                Err(CvxError::InvalidProblem(_))
            ));
            assert!(matches!(
                problem.compile(),
                Err(CvxError::InvalidProblem(_))
            ));
        }
    }

    #[test]
    fn test_validate_rejects_non_scalar_cone_arguments() {
        let x = variable(3);
        for bound in [variable(0), variable(2), variable((2, 1))] {
            for problem in [
                Problem::minimize(crate::atoms::quad_over_lin(&x, &bound)),
                Problem::minimize(sum(&x)).subject_to([Constraint::soc(bound, x.clone())]),
            ] {
                assert!(matches!(
                    problem.validate(),
                    Err(CvxError::InvalidProblem(_))
                ));
                assert!(matches!(
                    problem.compile(),
                    Err(CvxError::InvalidProblem(_))
                ));
                assert!(matches!(problem.solve(), Err(CvxError::InvalidProblem(_))));
            }
        }
    }

    #[test]
    fn test_minimize_convex_is_dcp() {
        let x = variable(5);
        let problem = Problem::minimize(norm2(&x));
        assert!(problem.is_dcp());
    }

    #[test]
    fn test_maximize_convex_not_dcp() {
        let x = variable(5);
        let problem = Problem::maximize(norm2(&x));
        assert!(!problem.is_dcp());
    }

    #[test]
    fn test_minimize_concave_not_dcp() {
        let x = variable(5);
        let neg_norm = -norm2(&x);
        let problem = Problem::minimize(neg_norm);
        assert!(!problem.is_dcp());
    }

    #[test]
    fn test_maximize_concave_is_dcp() {
        let x = variable(5);
        let neg_norm = -norm2(&x);
        let problem = Problem::maximize(neg_norm);
        assert!(problem.is_dcp());
    }

    #[test]
    fn test_problem_with_constraints() {
        let x = variable(5);
        let c = constant(1.0);
        let problem = Problem::minimize(sum(&x)).subject_to([x.ge(c)]);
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
