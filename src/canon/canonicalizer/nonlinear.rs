/*
Copyright 2026 CVXRust Authors
SPDX-License-Identifier: Apache-2.0
*/

//! Nonlinear atoms expressed with auxiliary variables and cone constraints.

use super::{CanonContext, CanonExpr, ConeConstraint};
use crate::atoms::broadcast::broadcast_elementwise_exprs;
use crate::canon::lin_expr::LinExpr;
use crate::expr::power::PowerKind;
use crate::expr::{Expr, ExprKind, Shape};

impl CanonContext<'_> {
    pub(super) fn canonicalize_norm1(&mut self, x: &Expr) -> CanonExpr {
        // ||x||_1 = sum(|x_i|)
        // Introduce t_i >= 0, -t_i <= x_i <= t_i
        // Then ||x||_1 = sum(t_i)
        let cx = self.canonicalize_expr(x, false).as_linear().clone();
        let cx = self.flatten_lin(&cx);
        let size = cx.size();
        let (_, t) = self.new_nonneg_aux_var(Shape::vector(size));

        // Constraints: t >= x, t >= -x
        // i.e., t - x >= 0, t + x >= 0
        self.constraints.push(ConeConstraint::NonNeg {
            a: t.add(&cx.neg()),
        });
        self.constraints
            .push(ConeConstraint::NonNeg { a: t.add(&cx) });

        // Return sum(t)
        self.canonicalize_sum_lin(&t)
    }

    pub(super) fn canonicalize_norm2(&mut self, x: &Expr) -> CanonExpr {
        // ||x||_2: Introduce t >= 0, SOC(t, x)
        let cx = self.canonicalize_expr(x, false).as_linear().clone();
        let (_, t) = self.new_nonneg_aux_var(Shape::scalar());

        // SOC constraint: ||x||_2 <= t
        self.constraints.push(ConeConstraint::Soc {
            t: t.clone(),
            x: cx,
        });

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_norm_inf(&mut self, x: &Expr) -> CanonExpr {
        // ||x||_{inf} = max(|x_i|)
        // Introduce t >= 0, -t <= x_i <= t for all i
        let cx = self.canonicalize_expr(x, false).as_linear().clone();
        let cx = self.flatten_lin(&cx);
        let size = cx.size();
        let (_, t) = self.new_nonneg_aux_var(Shape::scalar());

        // Expand t to match x's size
        let t_expanded = self.expand_scalar(&t, size);

        // Constraints: t >= x_i, t >= -x_i for all i
        self.constraints.push(ConeConstraint::NonNeg {
            a: t_expanded.add(&cx.neg()),
        });
        self.constraints.push(ConeConstraint::NonNeg {
            a: t_expanded.add(&cx),
        });

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_abs(&mut self, x: &Expr) -> CanonExpr {
        // |x| element-wise: same as norm1 but keeping element-wise
        let cx = self.canonicalize_expr(x, false).as_linear().clone();
        let shape = cx.shape.clone();
        let (_, t) = self.new_nonneg_aux_var(shape);

        // Constraints: t >= x, t >= -x
        self.constraints.push(ConeConstraint::NonNeg {
            a: t.add(&cx.neg()),
        });
        self.constraints
            .push(ConeConstraint::NonNeg { a: t.add(&cx) });

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_pos(&mut self, x: &Expr) -> CanonExpr {
        // pos(x) = max(x, 0)
        // Introduce t >= 0, t >= x
        let cx = self.canonicalize_expr(x, false).as_linear().clone();
        let shape = cx.shape.clone();
        let (_, t) = self.new_nonneg_aux_var(shape);

        // Constraint: t >= x, i.e., t - x >= 0
        self.constraints.push(ConeConstraint::NonNeg {
            a: t.add(&cx.neg()),
        });

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_neg_part(&mut self, x: &Expr) -> CanonExpr {
        // neg(x) = max(-x, 0) = pos(-x)
        let neg_x = Expr::new(ExprKind::Neg(x.clone()));
        self.canonicalize_pos(&neg_x)
    }

    pub(super) fn canonicalize_maximum(&mut self, exprs: &[Expr]) -> CanonExpr {
        // max(x_1, ..., x_n): Introduce t, t >= x_i for all i
        if exprs.is_empty() {
            panic!("maximum requires at least one expression");
        }
        let first_shape = exprs[0].shape();
        let all_same_shape = exprs.iter().all(|expr| expr.shape() == first_shape);
        let shape = if all_same_shape {
            first_shape
        } else {
            exprs
                .iter()
                .map(|expr| expr.shape())
                .reduce(|acc, shape| {
                    acc.broadcast(&shape)
                        .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", acc, shape))
                })
                .expect("maximum requires at least one expression")
        };
        let (_, t) = self.new_aux_var(shape);

        if all_same_shape {
            for e in exprs {
                let ce = self.canonicalize_expr(e, false).as_linear().clone();
                // t >= x_i, i.e., t - x_i >= 0
                self.constraints.push(ConeConstraint::NonNeg {
                    a: t.add(&ce.neg()),
                });
            }
            return CanonExpr::Linear(t);
        }

        let (_, exprs) = broadcast_elementwise_exprs(exprs.iter().cloned());
        for e in &exprs {
            let ce = self.canonicalize_expr(e, false).as_linear().clone();
            // t >= x_i, i.e., t - x_i >= 0
            self.constraints.push(ConeConstraint::NonNeg {
                a: t.add(&ce.neg()),
            });
        }

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_minimum(&mut self, exprs: &[Expr]) -> CanonExpr {
        // min(x_1, ..., x_n): Introduce t, t <= x_i for all i
        if exprs.is_empty() {
            panic!("minimum requires at least one expression");
        }
        let first_shape = exprs[0].shape();
        let all_same_shape = exprs.iter().all(|expr| expr.shape() == first_shape);
        let shape = if all_same_shape {
            first_shape
        } else {
            exprs
                .iter()
                .map(|expr| expr.shape())
                .reduce(|acc, shape| {
                    acc.broadcast(&shape)
                        .unwrap_or_else(|| panic!("cannot broadcast shapes {} and {}", acc, shape))
                })
                .expect("minimum requires at least one expression")
        };
        let (_, t) = self.new_aux_var(shape);

        if all_same_shape {
            for e in exprs {
                let ce = self.canonicalize_expr(e, false).as_linear().clone();
                // t <= x_i, i.e., x_i - t >= 0
                self.constraints.push(ConeConstraint::NonNeg {
                    a: ce.add(&t.neg()),
                });
            }
            return CanonExpr::Linear(t);
        }

        let (_, exprs) = broadcast_elementwise_exprs(exprs.iter().cloned());
        for e in &exprs {
            let ce = self.canonicalize_expr(e, false).as_linear().clone();
            // t <= x_i, i.e., x_i - t >= 0
            self.constraints.push(ConeConstraint::NonNeg {
                a: ce.add(&t.neg()),
            });
        }

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_exp(&mut self, x: &Expr) -> CanonExpr {
        // exp(x): Introduce t, add ExpCone(x, 1, t) meaning t >= exp(x)
        // Each element requires its own exponential cone constraint
        let cx = self.canonicalize_expr(x, false).as_linear().clone();

        // Create auxiliary variable t for the result
        let (t_var_id, t) = self.new_nonneg_aux_var(cx.shape.clone());
        let _ = t_var_id; // Mark as used

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = self.extract_element(&cx, i);
            let ti = self.extract_element(&t, i);
            let one_scalar = LinExpr::scalar(1.0);

            // (x_i, 1, t_i) in K_{exp} means t_i >= exp(x_i)
            self.constraints.push(ConeConstraint::ExpCone {
                x: xi,
                y: one_scalar,
                z: ti,
            });
        }

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_log(&mut self, x: &Expr) -> CanonExpr {
        // log(x): Introduce t, add ExpCone(t, 1, x) meaning t <= log(x)
        // Each element requires its own exponential cone constraint
        let cx = self.canonicalize_expr(x, false).as_linear().clone();

        // Create auxiliary variable t for the result
        let (t_var_id, t) = self.new_aux_var(cx.shape.clone());
        let _ = t_var_id; // Mark as used

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = self.extract_element(&cx, i);
            let ti = self.extract_element(&t, i);
            let one_scalar = LinExpr::scalar(1.0);

            // (t_i, 1, x_i) in K_{exp} means 1 * exp(t_i/1) <= x_i
            // which simplifies to exp(t_i) <= x_i, so t_i <= log(x_i)
            self.constraints.push(ConeConstraint::ExpCone {
                x: ti,
                y: one_scalar,
                z: xi,
            });
        }

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_entropy(&mut self, x: &Expr) -> CanonExpr {
        // entropy(x) = -x * log(x)
        // Using exp cone: (t, x, 1) in K_{exp} means x * exp(t/x) <= 1
        // which gives t <= -x * log(x) = entropy(x) (hypograph)
        let cx = self.canonicalize_expr(x, false).as_linear().clone();

        // Create auxiliary variable t for the result
        let (_t_var_id, t) = self.new_aux_var(cx.shape.clone());

        // Add one exp cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = self.extract_element(&cx, i);
            let ti = self.extract_element(&t, i);
            let one_scalar = LinExpr::scalar(1.0);

            // (t_i, x_i, 1) in K_{exp} means x_i * exp(t_i/x_i) <= 1
            // i.e., exp(t_i/x_i) <= 1/x_i, i.e., t_i/x_i <= -log(x_i)
            // i.e., t_i <= -x_i * log(x_i) = entropy(x_i)
            self.constraints.push(ConeConstraint::ExpCone {
                x: ti,
                y: xi,
                z: one_scalar,
            });
        }

        CanonExpr::Linear(t)
    }

    pub(super) fn canonicalize_power(
        &mut self,
        x: &Expr,
        p: f64,
        for_objective: bool,
    ) -> CanonExpr {
        let kind = PowerKind::classify(p).expect("power exponent must be finite");
        if kind == PowerKind::Identity {
            return self.canonicalize_expr(x, for_objective);
        }

        // Lower the operand even for x^0 to preserve its domain constraints.
        let cx = self.canonicalize_expr(x, false).as_linear().clone();
        if kind == PowerKind::Zero {
            let mut ones = LinExpr::zeros(cx.shape);
            ones.constant.fill(1.0);
            return CanonExpr::Linear(ones);
        }

        if kind == PowerKind::Convex {
            self.constraints
                .push(ConeConstraint::NonNeg { a: cx.clone() });
        }

        // Create auxiliary variable t for the result
        let (_, t) = self.new_nonneg_aux_var(cx.shape.clone());

        // Add one power cone constraint per element
        let n = cx.size();
        for i in 0..n {
            let xi = self.extract_element(&cx, i);
            let ti = self.extract_element(&t, i);
            let one_scalar = LinExpr::scalar(1.0);

            let cone = match kind {
                // (x, 1, t) in K_pow(p) means 0 <= t <= x^p.
                PowerKind::Concave => ConeConstraint::PowerCone {
                    x: xi,
                    y: one_scalar,
                    z: ti,
                    alpha: p,
                },
                // (t, 1, x) in K_pow(1/p) means t >= |x|^p.
                PowerKind::Even | PowerKind::Convex => ConeConstraint::PowerCone {
                    x: ti,
                    y: one_scalar,
                    z: xi,
                    alpha: 1.0 / p,
                },
                // Choose the smaller exponent to keep alpha strictly below 1.
                // Both orientations express t * x^(-p) >= 1.
                PowerKind::Negative if p >= -1.0 => ConeConstraint::PowerCone {
                    x: xi,
                    y: ti,
                    z: one_scalar,
                    alpha: -p / (1.0 - p),
                },
                PowerKind::Negative => ConeConstraint::PowerCone {
                    x: ti,
                    y: xi,
                    z: one_scalar,
                    alpha: 1.0 / (1.0 - p),
                },
                PowerKind::Zero | PowerKind::Identity => unreachable!(),
            };
            self.constraints.push(cone);
        }

        CanonExpr::Linear(t)
    }
}
