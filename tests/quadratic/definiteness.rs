/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

use cvxrust::prelude::*;
use nalgebra::DMatrix;

#[test]
fn quad_form_rejects_nearly_symmetric_indefinite_matrices() {
    for sign in [1.0, -1.0] {
        let x = variable(2);
        // The lower triangle is definite, but the symmetric part is indefinite.
        let p = constant(DMatrix::from_vec(
            2,
            2,
            vec![sign, sign, sign * (1.0 + 9e-11), sign * (1.0 + 1e-11)],
        ));
        let q = quad_form(&x, &p);
        let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
        for problem in [
            Problem::minimize(q.clone()),
            Problem::maximize(q),
            Problem::maximize(sum(&x)).subject_to([bound]),
        ] {
            assert!(!problem.is_dcp());
            assert!(matches!(problem.solve(), Err(CvxError::NotDcp(_))));
        }
    }
}

#[test]
fn quad_form_accepts_nearly_symmetric_definite_matrices() -> Result<()> {
    let off_diagonal = 1.0 + 4.5e-11;
    for sign in [1.0, -1.0] {
        let x = variable(2);
        let p = constant(DMatrix::from_vec(
            2,
            2,
            vec![2.0 * sign, sign, sign * (1.0 + 9e-11), 2.0 * sign],
        ));
        let q = quad_form(&x, &p);
        let objective = if sign > 0.0 {
            Problem::minimize(q.clone())
        } else {
            Problem::maximize(q.clone())
        };
        let problem = objective.subject_to([sum(&x).eq(1.0)]);
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        let expected = sign * (2.0 + off_diagonal) / 2.0;
        assert!((solution.value.unwrap() - expected).abs() < 1e-6);
        assert!((q.value(&solution)?.as_scalar()? - expected).abs() < 1e-6);

        let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
        let problem = Problem::maximize(sum(&x)).subject_to([bound]);
        assert!(problem.is_dcp());
        let solution = problem.solve().unwrap();
        assert_eq!(solution.status, SolveStatus::Optimal);
        let expected = (2.0 / (2.0 + off_diagonal)).sqrt();
        assert!((solution.value.unwrap() - expected).abs() < 1e-6);
        assert!((q.value(&solution)?.as_scalar()? - sign).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn quad_form_preserves_subnormal_diagonal_during_symmetrization() {
    for sign in [1.0, -1.0] {
        let x = variable(());
        let p = constant(DMatrix::from_vec(1, 1, vec![sign * f64::from_bits(1)]));
        let q = quad_form(&x, &p);
        let problem = if sign > 0.0 {
            Problem::minimize(q.clone())
        } else {
            Problem::maximize(q.clone())
        };
        assert!(problem.is_dcp());
        // The supported nonzero diagonal must still admit a cone factorization.
        let bound = if sign > 0.0 { q.le(1.0) } else { q.ge(-1.0) };
        Problem::minimize(constant(0.0))
            .subject_to([bound])
            .compile()
            .unwrap();
    }
}
