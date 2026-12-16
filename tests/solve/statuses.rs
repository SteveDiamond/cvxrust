/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Solver outcomes, including reduced accuracy and incomplete iterates.

use cvxrust::prelude::*;

fn limit_settings() -> [(Settings, SolveStatus); 2] {
    [
        (
            Settings {
                max_iter: 0,
                ..Settings::default()
            },
            SolveStatus::MaxIterations,
        ),
        (
            Settings {
                time_limit: 0.0,
                ..Settings::default()
            },
            SolveStatus::MaxTime,
        ),
    ]
}

#[test]
fn optimal_inaccurate_retains_solution_values() -> Result<()> {
    let x = variable(());
    let problem = Problem::minimize(x.clone()).subject_to([x.ge(1.0), x.le(2.0)]);
    let solution = problem
        .solve_with(Settings {
            // Full convergence requires a strictly positive gap tolerance;
            // Clarabel's default reduced tolerances still allow AlmostSolved.
            tol_gap_abs: 0.0,
            tol_gap_rel: 0.0,
            ..Settings::default()
        })
        .expect("a reduced-accuracy optimum should be returned");

    assert_eq!(solution.status, SolveStatus::OptimalInaccurate);
    assert!((solution.value.unwrap() - 1.0).abs() < 1e-5);
    assert!((x.value(&solution)?.as_scalar()? - 1.0).abs() < 1e-5);
    let constraints = problem.constraints();
    assert!((constraints[0].dual_value(&solution)?.as_scalar()? - 1.0).abs() < 1e-5);
    assert!(constraints[1].dual_value(&solution)?.as_scalar()?.abs() < 1e-5);
    assert_eq!(constraints.len(), 2);
    assert!(solution.dual(x.eq(0.0).id()).is_none());
    assert!(solution.iterations > 0);
    assert!(solution.solve_time.is_finite() && solution.solve_time >= 0.0);
    Ok(())
}

#[test]
fn small_socp_returns_a_labeled_solution() -> Result<()> {
    let x = variable(1);
    let problem = Problem::minimize(-sum(&x)).subject_to([sum_squares(&x).le(1e-7)]);
    let solution = problem
        .solve()
        .expect("the small SOCP should return its solution");

    // Whether Clarabel meets its full tolerances can vary by platform.
    assert!(matches!(
        solution.status,
        SolveStatus::Optimal | SolveStatus::OptimalInaccurate
    ));
    let optimum = 1e-7_f64.sqrt();
    let primal = solution.primal(x.id()).unwrap()[(0, 0)];
    // Use Clarabel's reduced absolute gap tolerance for this scaled problem.
    let tolerance = 5e-5;
    assert!(
        (solution.value.unwrap() + optimum).abs() < tolerance,
        "expected {}, got {:?}",
        -optimum,
        solution.value
    );
    assert!((primal - optimum).abs() < tolerance, "primal = {primal}");
    assert!((solution.value.unwrap() + primal).abs() < 1e-10);
    let constraints = problem.constraints();
    assert!(
        constraints[0]
            .dual_value(&solution)?
            .as_scalar()?
            .is_finite()
    );
    Ok(())
}

#[test]
fn limits_retain_iterates_with_objective_offsets_and_sense() -> Result<()> {
    for (settings, expected_status) in limit_settings() {
        for maximize in [false, true] {
            let x = variable(());
            let objective = constant(3.0) * &x + constant(7.0);
            let problem = if maximize {
                Problem::maximize(objective)
            } else {
                Problem::minimize(objective)
            };
            let problem = problem.subject_to([x.ge(1.0), x.le(2.0)]);
            let compiled = problem.compile()?;
            let solution = compiled
                .solve_with(settings.clone())
                .expect("a solver limit should return the current iterate");

            assert_eq!(solution.status, expected_status);
            let primal = x.value(&solution)?.as_scalar()?;
            let objective = solution.value.unwrap();
            assert!(primal.is_finite() && objective.is_finite());
            assert!((objective - (3.0 * primal + 7.0)).abs() < 1e-8);
            let raw_duals = compiled.raw_duals(&solution)?;
            assert_eq!(raw_duals.len(), 2);
            assert!(raw_duals.iter().all(|v| v.is_finite()));
            assert_eq!(solution.iterations, 0);
            assert!(solution.solve_time.is_finite() && solution.solve_time >= 0.0);
        }
    }
    Ok(())
}

#[test]
fn limits_evaluate_original_nonlinear_objectives() -> Result<()> {
    for (settings, expected_status) in limit_settings() {
        for sign in [1.0, -1.0] {
            let x = VariableBuilder::new(()).nonneg().build();
            let z = vstack(vec![3.0 * &x + constant(1.0), 4.0 * &x - constant(2.0)]);
            let objective = sign * norm2(&z) + constant(7.0);
            let problem = if sign > 0.0 {
                Problem::minimize(objective)
            } else {
                Problem::maximize(objective)
            };
            let problem = problem.subject_to([x.ge(1.0), x.le(2.0)]);
            let compiled = problem.compile()?;
            let solution = compiled
                .solve_with(settings.clone())
                .expect("a solver limit should return the current iterate");

            assert_eq!(solution.status, expected_status);
            let primal = x.value(&solution)?.as_scalar()?;
            let norm = (3.0 * primal + 1.0).hypot(4.0 * primal - 2.0);
            assert!((norm2(&z).value(&solution)?.as_scalar()? - norm).abs() < 1e-10);
            let expected = sign * norm + 7.0;
            let reported = solution.value.unwrap();
            assert!(
                (reported - expected).abs() < 1e-10,
                "expected {expected}, got {reported}"
            );
            let constraints = problem.constraints();
            assert!(
                constraints[0]
                    .dual_value(&solution)?
                    .as_scalar()?
                    .is_finite()
            );
            assert!(
                constraints[1]
                    .dual_value(&solution)?
                    .as_scalar()?
                    .is_finite()
            );
            assert!(compiled.constraint_rows(2).is_none());
            assert_eq!(solution.iterations, 0);
            assert!(solution.solve_time.is_finite() && solution.solve_time >= 0.0);
        }
    }
    Ok(())
}

#[test]
fn limit_duals_skip_implicit_bounds_and_auxiliary_constraints() -> Result<()> {
    for (settings, expected_status) in limit_settings() {
        let x = VariableBuilder::new(()).nonneg().build();
        let problem = Problem::minimize(norm2(&x)).subject_to([x.ge(1.0), x.le(2.0)]);
        let compiled = problem.compile()?;
        let solution = compiled
            .solve_with(settings)
            .expect("a solver limit should retain dual iterates");

        assert_eq!(solution.status, expected_status);
        let dual = compiled.raw_duals(&solution)?;
        // The cone rows are `x >= 0`, `t >= 0`, `x >= 1`, `x <= 2`,
        // followed by the auxiliary SOC for `||x||_2 <= t`.
        assert_eq!(dual.len(), 6);
        let constraints = problem.constraints();
        assert!((constraints[0].dual_value(&solution)?.as_scalar()? - dual[2]).abs() < 1e-10);
        assert!((constraints[1].dual_value(&solution)?.as_scalar()? - dual[3]).abs() < 1e-10);
        assert!(compiled.constraint_rows(2).is_none());
        assert!(solution.primal(x.id()).is_some());
    }
    Ok(())
}

fn assert_values_without_primal(solution: &Solution, x: &Expr) -> Result<()> {
    assert!(solution.primal(x.id()).is_none());
    assert!(matches!(
        x.value(solution),
        Err(CvxError::InvalidProblem(_))
    ));
    assert!(matches!(
        abs(x).value(solution),
        Err(CvxError::InvalidProblem(_))
    ));
    assert!((constant(7.0).value(solution)?.as_scalar()? - 7.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn infeasible_outcomes_have_infinity_with_the_objective_sense() -> Result<()> {
    for maximize in [false, true] {
        let x = variable(());
        let problem = if maximize {
            Problem::maximize(x.clone())
        } else {
            Problem::minimize(x.clone())
        };
        let problem = problem.subject_to([x.ge(1.0), x.le(0.0)]);
        let solution = super::solve_without_iterates(&problem);

        assert_eq!(solution.status, SolveStatus::Infeasible);
        let expected = if maximize {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        assert_eq!(solution.value, Some(expected));
        assert_values_without_primal(&solution, &x)?;
    }
    Ok(())
}

#[test]
fn unbounded_outcomes_have_infinity_with_the_objective_sense() -> Result<()> {
    for maximize in [false, true] {
        let x = variable(());
        let problem = if maximize {
            Problem::maximize(x.clone()).subject_to([x.ge(0.0)])
        } else {
            Problem::minimize(x.clone()).subject_to([x.le(0.0)])
        };
        let solution = super::solve_without_iterates(&problem);

        assert_eq!(solution.status, SolveStatus::Unbounded);
        let expected = if maximize {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        assert_eq!(solution.value, Some(expected));
        assert_values_without_primal(&solution, &x)?;
    }
    Ok(())
}
