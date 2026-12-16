/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Reusable conic problem data and recovery of user-facing solutions.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use nalgebra_sparse::CscMatrix;

use super::{Cone, ModelData, Objective, Problem, finish_solution, sorted_variables};
use crate::canon::constraints::canonicalize_constraint;
use crate::canon::{ConeConstraint, LinExpr, VariableDomains, canonicalize};
use crate::constraints::{ConstraintId, ConstraintKind};
use crate::error::{CvxError, Result};
use crate::expr::eval::eval_expression;
use crate::expr::{Evaluable, Expr, ExprId, Shape};
use crate::solver::{
    Settings, Solution, SolveStatus, StuffedProblem, solve, stuff_problem, unpack_array,
};

/// A validated conic problem produced by [`Problem::compile`].
///
/// The compiled form minimizes `(1/2) x^T P x + q^T x + objective_offset`
/// subject to `A x + s = b`, with `s` in the product of [`Self::cones`].
/// Maximization negates the original objective before compilation. The data
/// include auxiliary variables and constraints introduced by canonicalization.
#[derive(Debug)]
pub struct CompiledProblem {
    objective: Objective,
    data: StuffedProblem,
    constraints: Vec<DualRecovery>,
    positive_denominators: Vec<Expr>,
    // Identify this compilation without keeping its matrices alive in solutions.
    token: Arc<()>,
}

#[derive(Debug)]
struct DualRecovery {
    id: ConstraintId,
    rows: Range<usize>,
    shape: Shape,
}

impl CompiledProblem {
    pub(super) fn new(problem: &Problem, model: ModelData) -> Result<Self> {
        let mut variables = sorted_variables(model.shapes);
        let original_count = variables.len();
        let objective = match &problem.objective {
            Objective::Minimize(e) => e.clone(),
            Objective::Maximize(e) => -e.clone(),
        };
        let mut domains = VariableDomains::default();
        let canonical = canonicalize(&objective, true, &mut domains);
        let quadratic = canonical.expr.into_quadratic();
        variables.extend(canonical.aux_vars);
        let mut cones = canonical.constraints;
        let mut explicit = Vec::with_capacity(problem.constraints.len());

        for constraint in &problem.constraints {
            let canonical = canonicalize_constraint(constraint, &mut domains);
            // The first cone represents the explicit constraint. Subsequent
            // cones model its component expressions and domain restrictions.
            explicit.push(cones.len());
            cones.extend(canonical.cone_constraints);
            variables.extend(canonical.aux_vars);
        }

        // Clarabel requires a nonempty primal vector. A fixed scalar lets
        // constant models use the same solve path as other problems.
        if variables.iter().all(|(_, shape)| shape.size() == 0) {
            let id = ExprId::new();
            variables.push((id, Shape::scalar()));
            cones.push(ConeConstraint::Zero {
                a: LinExpr::variable(id, Shape::scalar()),
            });
        }

        let mut data = stuff_problem(&quadratic, &cones, &variables);
        data.validate()?;

        // Keep auxiliary columns in the conic data, but recover only the
        // variables that occur in the model.
        for (id, _) in &variables[original_count..] {
            data.var_map.positions.remove(id);
        }

        let rows = std::mem::take(&mut data.constraint_rows);
        let mut constraints = Vec::with_capacity(explicit.len());
        for (constraint, index) in problem.constraints.iter().zip(explicit) {
            let rows = rows[index].clone();
            let shape = match constraint.kind() {
                ConstraintKind::Zero(e) | ConstraintKind::Nonnegative(e) => e.try_shape()?,
                ConstraintKind::SecondOrder { .. } => Shape::vector(rows.len()),
            };
            if shape.size() != rows.len() {
                return Err(CvxError::InvalidProblem(format!(
                    "Constraint shape {shape} does not match {} cone rows",
                    rows.len()
                )));
            }
            constraints.push(DualRecovery {
                id: constraint.id(),
                rows,
                shape,
            });
        }

        // IDs are assigned after the operands are built, so an inner
        // denominator precedes any outer one that references it.
        let mut positive_denominators: Vec<_> = model.positive_denominators.into_values().collect();
        positive_denominators.sort_unstable_by_key(|expr| expr.id().raw());
        Ok(Self {
            objective: problem.objective.clone(),
            data,
            constraints,
            positive_denominators,
            token: Arc::new(()),
        })
    }

    /// Solve the compiled problem with default settings.
    pub fn solve(&self) -> Result<Solution> {
        self.solve_with(Settings::default())
    }

    /// Reuse the compiled data with the given solver settings.
    ///
    /// The objective, variable values, and explicit duals correspond to the
    /// original problem. See [`Problem::solve_with`] for outcome handling.
    pub fn solve_with(&self, settings: Settings) -> Result<Solution> {
        let mut solution = solve(&self.data, &settings)?;
        if matches!(
            solution.status,
            SolveStatus::Optimal | SolveStatus::OptimalInaccurate
        ) {
            self.check_denominators(&solution)?;
        }
        solution.compilation = Some(Arc::clone(&self.token));
        if let Some(raw) = &solution.raw_dual {
            for constraint in &self.constraints {
                let dual = unpack_array(&raw[constraint.rows.clone()], &constraint.shape);
                solution.dual.insert(constraint.id, dual);
            }
        }
        finish_solution(solution, &self.objective)
    }

    fn check_denominators(&self, point: &impl Evaluable) -> Result<()> {
        // Reuse only the scalar denominators, and only at this solution.
        let mut checked = HashMap::with_capacity(self.positive_denominators.len());
        for denominator in &self.positive_denominators {
            let value = eval_expression(denominator, point, |id| checked.get(&id).cloned())?;
            let y = value.as_scalar()?;
            if !y.is_finite() || y <= 0.0 {
                return Err(CvxError::SolverError(format!(
                    "Solver reported an optimum with quad_over_lin denominator {y}, expected a finite positive value"
                )));
            }
            checked.insert(denominator.id(), value);
        }
        Ok(())
    }

    /// Upper triangle of the symmetric quadratic cost matrix `P`.
    pub fn p(&self) -> &CscMatrix<f64> {
        &self.data.p
    }

    /// Linear cost vector `q`.
    pub fn q(&self) -> &[f64] {
        &self.data.q
    }

    /// Constraint matrix `A`.
    pub fn a(&self) -> &CscMatrix<f64> {
        &self.data.a
    }

    /// Right-hand side `b`.
    pub fn b(&self) -> &[f64] {
        &self.data.b
    }

    /// Cone blocks in solver row order.
    pub fn cones(&self) -> &[Cone] {
        &self.data.cones
    }

    /// Constant term of the compiled minimization objective.
    pub fn objective_offset(&self) -> f64 {
        self.data.objective_offset
    }

    /// Column range of an original variable, flattened in column-major order.
    pub fn variable_columns(&self, id: ExprId) -> Option<Range<usize>> {
        self.data
            .var_map
            .get(id)
            .map(|(start, size)| start..start + size)
    }

    /// Solver rows of the explicit constraint at the given zero-based index
    /// in [`Problem::constraints`]. Auxiliary constraints do not count.
    pub fn constraint_rows(&self, index: usize) -> Option<Range<usize>> {
        self.constraints
            .get(index)
            .map(|constraint| constraint.rows.clone())
    }

    /// All dual entries in solver order, including implicit bounds and
    /// auxiliary constraints.
    ///
    /// Returns an error if the solution came from a different compilation,
    /// even of the same model, or if no dual iterate is available.
    ///
    /// ```
    /// use cvxrust::prelude::*;
    /// # fn main() -> Result<()> {
    /// let x = variable(2);
    /// let compiled = Problem::minimize(sum(&x)).subject_to([x.ge(1.0)]).compile()?;
    /// let solution = compiled.solve()?;
    /// assert_eq!(solution.status, SolveStatus::Optimal);
    /// let duals = compiled.raw_duals(&solution)?;
    /// println!("Dual values = {duals:?}");
    /// # Ok(())
    /// # }
    /// ```
    pub fn raw_duals<'s>(&self, solution: &'s Solution) -> Result<&'s [f64]> {
        if !solution
            .compilation
            .as_ref()
            .is_some_and(|token| Arc::ptr_eq(token, &self.token))
        {
            return Err(CvxError::InvalidProblem(
                "Solution belongs to a different compilation".into(),
            ));
        }
        solution
            .raw_dual
            .as_deref()
            .ok_or_else(|| CvxError::InvalidProblem("Solution has no dual iterate".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::{norm2, quad_form, quad_over_lin, sum, sum_squares};
    use crate::constraints::Constraint;
    use crate::expr::{constant, variable};
    use crate::solver::SolveStatus;
    use nalgebra::DMatrix;

    #[test]
    fn nested_denominators_are_checked_once_per_point() -> Result<()> {
        use crate::expr::Array;
        use std::cell::Cell;

        struct Point {
            x: Array,
            reads: Cell<usize>,
        }
        impl Evaluable for Point {
            fn primal(&self, _: ExprId) -> Option<&Array> {
                self.reads.set(self.reads.get() + 1);
                Some(&self.x)
            }
        }

        let x = variable(());
        let y = (0..8).fold(x, |d, _| constant(2.0) - quad_over_lin(&constant(1.0), &d));
        let compiled = Problem::minimize(quad_over_lin(&constant(1.0), &y)).compile()?;
        let mut point = Point {
            x: Array::Scalar(1.0),
            reads: Cell::new(0),
        };
        compiled.check_denominators(&point)?;
        assert_eq!(point.reads.get(), 1);
        point.x = Array::Scalar(0.5);
        assert!(matches!(
            compiled.check_denominators(&point),
            Err(CvxError::SolverError(_))
        ));
        Ok(())
    }

    #[test]
    fn primal_recovery_omits_all_auxiliary_variables() -> Result<()> {
        let rank_one = DMatrix::from_element(2, 2, 1.0);
        for model in [
            Problem::minimize(constant(3.0)),
            Problem::maximize(-sum_squares(&constant(vec![1.0, 2.0]))),
            Problem::minimize(quad_form(&constant(vec![1.0, 2.0]), &constant(rank_one))),
            Problem::minimize(constant(0.0)).subject_to([constant(1.0).ge(0.0)]),
            Problem::minimize(constant(4.0)).subject_to([
                constant(vec![1.0, 2.0]).ge(0.0),
                constant(2.0).eq(2.0),
                Constraint::soc(constant(5.0), constant(vec![3.0, 4.0])),
            ]),
        ] {
            let compiled = model.compile()?;
            let solution = compiled.solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert!(solution.primal.unwrap().is_empty());
            assert_eq!(compiled.q().len(), 1);
            assert!(compiled.data.var_map.positions.is_empty());
        }

        // A model with only empty variables also needs a fixed scalar column.
        for shape in [
            Shape::vector(0),
            Shape::matrix(3, 0),
            Shape::matrix(0, 2),
            Shape::matrix(0, 0),
        ] {
            let empty = variable(shape);
            let solution = Problem::minimize(sum(&empty)).solve()?;
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_eq!(solution.primal.as_ref().unwrap().len(), 1);
            assert_eq!(solution.primal(empty.id()).unwrap().size(), 0);
        }

        let x = variable(2);
        let model = Problem::minimize(norm2(&x))
            .subject_to([x.ge(1.0)])
            .compile()?;
        let solution = model.solve()?;
        assert_eq!(solution.status, SolveStatus::Optimal);
        assert!(model.q().len() > 2);
        assert_eq!(model.data.var_map.positions.len(), 1);
        assert_eq!(model.variable_columns(x.id()), Some(0..2));
        assert_eq!(solution.primal.as_ref().unwrap().len(), 1);
        assert!(solution.primal(x.id()).is_some());
        Ok(())
    }

    #[test]
    fn infeasible_constant_constraints_have_no_primal_iterate() -> Result<()> {
        for constraint in [
            constant(1.0).eq(2.0),
            constant(vec![1.0, -1.0]).ge(0.0),
            Constraint::soc(constant(4.0), constant(vec![3.0, 4.0])),
        ] {
            let compiled = Problem::minimize(constant(7.0))
                .subject_to([constraint])
                .compile()?;
            assert!(compiled.data.var_map.positions.is_empty());
            let solution = compiled.solve()?;
            assert_eq!(solution.status, SolveStatus::Infeasible);
            assert!(solution.primal.is_none());
            assert!(solution.raw_dual.is_none());
            assert!(solution.dual.is_empty());
        }
        Ok(())
    }

    #[test]
    fn certificates_are_not_solution_iterates() -> Result<()> {
        let x = variable(());
        for (problem, expected) in [
            (
                Problem::minimize(x.clone()).subject_to([x.ge(1.0), x.le(0.0)]),
                SolveStatus::Infeasible,
            ),
            (
                Problem::minimize(x.clone()).subject_to([x.le(0.0)]),
                SolveStatus::Unbounded,
            ),
        ] {
            let model = problem.compile()?;
            let solution = model.solve()?;
            assert_eq!(solution.status, expected);
            assert!(solution.primal.is_none());
            assert!(solution.raw_dual.is_none());
            assert!(solution.dual.is_empty());
            assert!(model.raw_duals(&solution).is_err());
        }
        Ok(())
    }

    #[test]
    fn raw_duals_track_the_same_compilation_across_solves_and_solution_clones() -> Result<()> {
        let x = variable(());
        let problem = Problem::minimize(x.clone()).subject_to([x.ge(1.0)]);
        let first = problem.compile()?;
        let second = problem.compile()?;
        for solution in [
            first.solve()?,
            first.solve_with(Settings::default())?.clone(),
        ] {
            assert_eq!(solution.status, SolveStatus::Optimal);
            assert_eq!(first.raw_duals(&solution)?.len(), 1);
            assert!(matches!(
                second.raw_duals(&solution),
                Err(CvxError::InvalidProblem(_))
            ));
        }
        assert!(first.raw_duals(&problem.solve()?).is_err());
        Ok(())
    }
}
