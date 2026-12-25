//! Embedded Error Controller for Dynamic Fractional Memory Adaptation.

use crate::dyadic_quadrature::{DyadicSOEGenerator, SOEWeights};
use crate::projection::{apply_state_transition, compute_projection_matrix_with_horizon};
use crate::special::gamma;

/// Type of memory mode reconfiguration event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventType {
    Expand,
    Prune,
    Reconfigure,
}

impl EventType {
    pub fn as_str(&self) -> &'static str {
        match self {
            EventType::Expand => "expand",
            EventType::Prune => "prune",
            EventType::Reconfigure => "reconfigure",
        }
    }
}

/// Records a single representation adaptation event for the adjoint solver.
#[derive(Clone, Debug)]
pub struct AdaptationEvent {
    pub step_idx: usize,
    pub t: f64,
    pub k_old: usize,
    pub k_new: usize,
    /// Row-major projection matrix R of shape (k_new, k_old).
    pub r: Vec<f64>,
    pub error_est: f64,
    pub event_type: EventType,
}

/// Monitors memory truncation error and dynamically adapts K(t) and M(t).
#[derive(Clone, Debug)]
pub struct MemoryErrorController {
    pub beta: f64,
    pub delta_t: f64,
    pub t_horizon: f64,
    pub tol: f64,
    pub k_min: usize,
    pub k_max: usize,
    pub delta_k: usize,
    pub prune_tol: f64,
    pub patience: usize,

    generator: DyadicSOEGenerator,
    pub current_soe: SOEWeights,
    pub current_k: usize,

    shadow_delta: usize,
    pub shadow_soe: SOEWeights,
    /// Shape (shadow_k, current_k) row-major.
    pub r_to_shadow: Vec<f64>,

    pub events: Vec<AdaptationEvent>,
    consecutive_low_error: usize,
    pub cooldown: usize,
    pub active_modes_history: Vec<usize>,
    gamma_factor: f64,
}

impl MemoryErrorController {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        beta: f64,
        delta_t: f64,
        t_horizon: f64,
        tol: f64,
        k_init: usize,
        k_min: usize,
        k_max: usize,
        delta_k: usize,
        prune_ratio: f64,
        patience: usize,
        gl_order: usize,
    ) -> Self {
        let generator = DyadicSOEGenerator::new(gl_order);
        let current_soe = generator.generate(beta, delta_t, t_horizon, tol, Some(k_init));
        let current_k = current_soe.num_modes;

        let shadow_delta = delta_k.max(4);
        let shadow_soe =
            generator.generate(beta, delta_t, t_horizon, tol * 0.1, Some(current_k + shadow_delta));
        let r_to_shadow = compute_projection_matrix_with_horizon(
            &current_soe.lambdas,
            &shadow_soe.lambdas,
            1e-10,
            Some(t_horizon),
        );

        Self {
            beta,
            delta_t,
            t_horizon,
            tol,
            k_min,
            k_max,
            delta_k,
            prune_tol: prune_ratio * tol,
            patience,
            generator,
            current_soe,
            current_k,
            shadow_delta,
            shadow_soe,
            r_to_shadow,
            events: Vec::new(),
            consecutive_low_error: 0,
            cooldown: 0,
            active_modes_history: Vec::new(),
            gamma_factor: 1.0 / gamma(beta),
        }
    }

    /// Reconstructs memory contribution: M(t) = (1 / \Gamma(\beta)) \sum_{k=1}^K w_k m_k(t).
    pub fn compute_memory_contribution(&self, m_state: &[f64]) -> Vec<f64> {
        let k = self.current_k;
        assert_eq!(m_state.len() % k, 0);
        let d = m_state.len() / k;
        let mut out = vec![0.0; d];
        for i in 0..d {
            let row = &m_state[i * k..(i + 1) * k];
            let mut sum = 0.0;
            for j in 0..k {
                sum += row[j] * self.current_soe.weights[j];
            }
            out[i] = self.gamma_factor * sum;
        }
        out
    }

    /// Estimates local memory error using embedded shadow modes.
    pub fn estimate_error(&self, m_state: &[f64], z_curr: Option<&[f64]>) -> f64 {
        let m_curr = self.compute_memory_contribution(m_state);
        let k_shadow = self.shadow_soe.num_modes;
        let m_shadow_approx = apply_state_transition(m_state, &self.r_to_shadow, self.current_k, k_shadow);

        let d = m_curr.len();
        let mut diff_sq = 0.0;
        let mut m_curr_sq = 0.0;
        for i in 0..d {
            let s_row = &m_shadow_approx[i * k_shadow..(i + 1) * k_shadow];
            let mut sum = 0.0;
            for j in 0..k_shadow {
                sum += s_row[j] * self.shadow_soe.weights[j];
            }
            let m_sh = self.gamma_factor * sum;
            let diff = m_curr[i] - m_sh;
            diff_sq += diff * diff;
            m_curr_sq += m_curr[i] * m_curr[i];
        }

        let norm_z = match z_curr {
            Some(z) => z.iter().map(|&v| v * v).sum::<f64>().sqrt(),
            None => m_curr_sq.sqrt(),
        };
        let denom = norm_z + 1.0;
        diff_sq.sqrt() / denom
    }

    /// Checks memory error at current step and reconfigures memory modes if necessary.
    pub fn step_adaptation(
        &mut self,
        step_idx: usize,
        t: f64,
        m_state: Vec<f64>,
        z_curr: Option<&[f64]>,
    ) -> (Vec<f64>, Option<AdaptationEvent>) {
        self.active_modes_history.push(self.current_k);
        let error_est = self.estimate_error(&m_state, z_curr);

        let mut next_m = m_state;
        let mut event: Option<AdaptationEvent> = None;

        if self.cooldown > 0 {
            self.cooldown -= 1;
        } else if step_idx >= 3 {
            if error_est > self.tol && self.current_k < self.k_max {
                let new_k = self.k_max.min(self.current_k + self.delta_k);
                let ev = self.reconfigure(step_idx, t, new_k, error_est, EventType::Expand);
                next_m = apply_state_transition(&next_m, &ev.r, ev.k_old, ev.k_new);
                self.consecutive_low_error = 0;
                self.cooldown = 6;
                event = Some(ev);
            } else if error_est < self.prune_tol && self.current_k > self.k_min {
                self.consecutive_low_error += 1;
                if self.consecutive_low_error >= self.patience {
                    let new_k = self.k_min.max(self.current_k - self.delta_k);
                    let ev = self.reconfigure(step_idx, t, new_k, error_est, EventType::Prune);
                    next_m = apply_state_transition(&next_m, &ev.r, ev.k_old, ev.k_new);
                    self.consecutive_low_error = 0;
                    self.cooldown = 8;
                    event = Some(ev);
                }
            } else {
                self.consecutive_low_error = 0;
            }
        }

        if let Some(ref ev) = event {
            self.events.push(ev.clone());
        }

        (next_m, event)
    }

    fn reconfigure(
        &mut self,
        step_idx: usize,
        t: f64,
        new_k_req: usize,
        error_est: f64,
        event_type: EventType,
    ) -> AdaptationEvent {
        let old_k = self.current_k;
        let new_soe = self
            .generator
            .generate(self.beta, self.delta_t, self.t_horizon, self.tol, Some(new_k_req));
        let new_k = new_soe.num_modes;
        let active_horizon = t.max(self.delta_t);
        let r = compute_projection_matrix_with_horizon(
            &self.current_soe.lambdas,
            &new_soe.lambdas,
            1e-10,
            Some(active_horizon),
        );

        self.current_k = new_k;
        self.current_soe = new_soe;

        self.shadow_soe = self.generator.generate(
            self.beta,
            self.delta_t,
            self.t_horizon,
            self.tol * 0.1,
            Some(new_k + self.shadow_delta),
        );
        self.r_to_shadow = compute_projection_matrix_with_horizon(
            &self.current_soe.lambdas,
            &self.shadow_soe.lambdas,
            1e-10,
            Some(self.t_horizon),
        );

        AdaptationEvent {
            step_idx,
            t,
            k_old: old_k,
            k_new: new_k,
            r,
            error_est,
            event_type,
        }
    }

    pub fn average_modes(&self) -> f64 {
        if self.active_modes_history.is_empty() {
            return self.current_k as f64;
        }
        let sum: usize = self.active_modes_history.iter().sum();
        (sum as f64) / (self.active_modes_history.len() as f64)
    }

    pub fn max_modes(&self) -> usize {
        self.active_modes_history
            .iter()
            .copied()
            .max()
            .unwrap_or(self.current_k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_startup_grace_and_cooldown() {
        let mut ctrl =
            MemoryErrorController::new(0.85, 0.01, 5.0, 1e-3, 8, 4, 32, 4, 0.05, 3, 4);
        let mut m = vec![0.0; 8];
        let z = [1.0, 0.0];
        for step in 0..3 {
            let (m_next, ev) = ctrl.step_adaptation(step, (step as f64) * 0.01, m, Some(&z));
            assert!(ev.is_none());
            assert_eq!(ctrl.current_k, 8);
            m = m_next;
        }

        // Now force large error
        let mut m_large = vec![5.0; 8];
        let z_small = [0.1, 0.1];
        let (m_next, ev1) = ctrl.step_adaptation(3, 0.03, m_large, Some(&z_small));
        assert!(ev1.is_some());
        assert_eq!(ev1.unwrap().event_type, EventType::Expand);
        assert_eq!(ctrl.current_k, 12);
        assert_eq!(ctrl.cooldown, 6);
        m_large = m_next;

        for step in 4..10 {
            let (m_next, ev_cd) =
                ctrl.step_adaptation(step, (step as f64) * 0.01, m_large, Some(&z_small));
            assert!(ev_cd.is_none());
            assert_eq!(ctrl.current_k, 12);
            m_large = m_next;
        }
    }
}
