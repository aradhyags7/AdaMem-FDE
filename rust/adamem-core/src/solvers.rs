//! Core Fractional Differential Equation Solvers in Pure Rust:
//! - FullHistoryFDESolver (Diethelm ABM O(N^2))
//! - FixedSOEFDESolver (ETD-RK2 O(N K))
//! - AdaptiveSOEFDESolver (AdaMem-FDE O(N \bar{K}))
//! - IncommensurateSOEFDESolver (Multi-order \vec{\beta})

use crate::controller::{AdaptationEvent, MemoryErrorController};
use crate::dyadic_quadrature::{DyadicSOEGenerator, SOEWeights};
use crate::special::gamma;
use crate::systems::VectorField;

/// Computes exact ETD-RK2 operators (E, phi_1, phi_2) for given poles and step size dt.
#[inline]
pub fn compute_etd_operators_into(
    lambdas: &[f64],
    dt: f64,
    e_out: &mut [f64],
    p1_out: &mut [f64],
    p2_out: &mut [f64],
) {
    for i in 0..lambdas.len() {
        let lam_dt = lambdas[i] * dt;
        let e = (-lam_dt).exp();
        e_out[i] = e;
        if lam_dt < 1e-4 {
            let l2 = lam_dt * lam_dt;
            p1_out[i] = 1.0 - 0.5 * lam_dt + (1.0 / 6.0) * l2;
            p2_out[i] = 0.5 - (1.0 / 6.0) * lam_dt + (1.0 / 24.0) * l2;
        } else {
            p1_out[i] = (1.0 - e) / lam_dt;
            p2_out[i] = (e - 1.0 + lam_dt) / (lam_dt * lam_dt);
        }
    }
}

/// Full-History Adams-Bashforth-Moulton Predictor-Corrector Solver (O(N^2)).
pub struct FullHistoryFDESolver {
    pub beta: f64,
}

impl FullHistoryFDESolver {
    pub fn new(beta: f64) -> Self {
        assert!(beta > 0.0 && beta <= 1.0, "Expected 0 < beta <= 1");
        Self { beta }
    }

    pub fn solve<F: VectorField>(
        &self,
        f: &F,
        z0: &[f64],
        t_grid: &[f64],
    ) -> Vec<f64> {
        let n_steps = t_grid.len() - 1;
        let d = z0.len();
        let dt = t_grid[1] - t_grid[0];
        let beta = self.beta;

        let dt_beta = dt.powf(beta);
        let coeff_p = dt_beta / gamma(beta + 1.0);
        let coeff_c = dt_beta / gamma(beta + 2.0);

        let mut z = vec![0.0; (n_steps + 1) * d];
        let mut f_evals = vec![0.0; (n_steps + 1) * d];

        z[..d].copy_from_slice(z0);
        f.eval(z0, t_grid[0], &mut f_evals[..d]);

        let mut z_pred = vec![0.0; d];
        let mut f_pred = vec![0.0; d];
        let mut pred_sum = vec![0.0; d];
        let mut corr_sum = vec![0.0; d];

        for n in 0..n_steps {
            let t_next = t_grid[n + 1];

            pred_sum.fill(0.0);
            for j in 0..=n {
                let b = ((n + 1 - j) as f64).powf(beta) - ((n - j) as f64).powf(beta);
                let f_row = &f_evals[j * d..(j + 1) * d];
                for i in 0..d {
                    pred_sum[i] += b * f_row[i];
                }
            }
            for i in 0..d {
                z_pred[i] = z0[i] + coeff_p * pred_sum[i];
            }
            f.eval(&z_pred, t_next, &mut f_pred);

            corr_sum.fill(0.0);
            let a0 = if n == 0 {
                1.0
            } else {
                (n as f64).powf(beta + 1.0) - ((n as f64) - beta) * ((n + 1) as f64).powf(beta)
            };
            for i in 0..d {
                corr_sum[i] += a0 * f_evals[i];
            }
            for j in 1..=n {
                let a = ((n - j + 2) as f64).powf(beta + 1.0)
                    - 2.0 * ((n - j + 1) as f64).powf(beta + 1.0)
                    + ((n - j) as f64).powf(beta + 1.0);
                let f_row = &f_evals[j * d..(j + 1) * d];
                for i in 0..d {
                    corr_sum[i] += a * f_row[i];
                }
            }

            let z_next_slice = &mut z[(n + 1) * d..(n + 2) * d];
            for i in 0..d {
                z_next_slice[i] = z0[i] + coeff_c * (corr_sum[i] + f_pred[i]);
            }
            let z_curr_copy = z[(n + 1) * d..(n + 2) * d].to_vec();
            f.eval(&z_curr_copy, t_next, &mut f_evals[(n + 1) * d..(n + 2) * d]);
        }

        z
    }
}

/// Fixed-Order SOE FDE Solver using ETD-RK2.
pub struct FixedSOEFDESolver {
    pub beta: f64,
    pub num_modes: usize,
    pub tol: f64,
    pub delta_t: Option<f64>,
    pub t_horizon: Option<f64>,
    pub soe_weights: Option<SOEWeights>,
}

impl FixedSOEFDESolver {
    pub fn new(beta: f64, num_modes: usize) -> Self {
        Self {
            beta,
            num_modes,
            tol: 1e-4,
            delta_t: None,
            t_horizon: None,
            soe_weights: None,
        }
    }

    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn solve<F: VectorField>(
        &mut self,
        f: &F,
        z0: &[f64],
        t_grid: &[f64],
    ) -> Vec<f64> {
        let n_steps = t_grid.len() - 1;
        let d = z0.len();

        let mut dt_min = f64::INFINITY;
        for n in 0..n_steps {
            let dt = t_grid[n + 1] - t_grid[n];
            if dt < dt_min {
                dt_min = dt;
            }
        }
        let t_span = t_grid[n_steps] - t_grid[0];
        let gamma_factor = 1.0 / gamma(self.beta);

        if self.soe_weights.is_none() {
            let dt_ref = self.delta_t.unwrap_or(dt_min);
            let t_ref = self.t_horizon.unwrap_or(t_span);
            let gen = DyadicSOEGenerator::new(4);
            self.soe_weights = Some(gen.generate(self.beta, dt_ref, t_ref, self.tol, Some(self.num_modes)));
        }

        let soe = self.soe_weights.as_ref().unwrap();
        let k = soe.num_modes;
        self.num_modes = k;

        let mut z = vec![0.0; (n_steps + 1) * d];
        z[..d].copy_from_slice(z0);

        let mut m = vec![0.0; d * k];
        let mut m_pred = vec![0.0; d * k];
        let mut f_curr = vec![0.0; d];
        let mut f_pred = vec![0.0; d];
        let mut z_pred = vec![0.0; d];

        let mut e_vec = vec![0.0; k];
        let mut p1_vec = vec![0.0; k];
        let mut p2_vec = vec![0.0; k];

        let dt0 = t_grid[1] - t_grid[0];
        let is_uniform = (0..n_steps).all(|n| ((t_grid[n + 1] - t_grid[n]) - dt0).abs() <= 1e-7 + 1e-4 * dt0.abs());
        if is_uniform {
            compute_etd_operators_into(&soe.lambdas, dt0, &mut e_vec, &mut p1_vec, &mut p2_vec);
        }

        for n in 0..n_steps {
            let t_curr = t_grid[n];
            let t_next = t_grid[n + 1];
            let dt_n = t_next - t_curr;

            if !is_uniform {
                compute_etd_operators_into(&soe.lambdas, dt_n, &mut e_vec, &mut p1_vec, &mut p2_vec);
            }

            let z_n = &z[n * d..(n + 1) * d];
            f.eval(z_n, t_curr, &mut f_curr);

            // Stage 1: Predictor
            for i in 0..d {
                let fc = f_curr[i];
                let mut sum_w = 0.0;
                for j in 0..k {
                    let idx = i * k + j;
                    let mp = e_vec[j] * m[idx] + dt_n * p1_vec[j] * fc;
                    m_pred[idx] = mp;
                    sum_w += soe.weights[j] * mp;
                }
                z_pred[i] = z0[i] + gamma_factor * sum_w;
            }

            f.eval(&z_pred, t_next, &mut f_pred);

            // Stage 2: Corrector
            let z_next = &mut z[(n + 1) * d..(n + 2) * d];
            for i in 0..d {
                let df = f_pred[i] - f_curr[i];
                let mut sum_w = 0.0;
                for j in 0..k {
                    let idx = i * k + j;
                    let m_val = m_pred[idx] + dt_n * p2_vec[j] * df;
                    m[idx] = m_val;
                    sum_w += soe.weights[j] * m_val;
                }
                z_next[i] = z0[i] + gamma_factor * sum_w;
            }
        }

        z
    }
}

/// Output structure of AdaptiveSOEFDESolver.
#[derive(Clone, Debug)]
pub struct SolverSolution {
    pub z: Vec<f64>,
    pub d: usize,
    pub n_steps: usize,
    pub m_final: Vec<f64>,
    pub events: Vec<AdaptationEvent>,
    pub modes_history: Vec<usize>,
    pub avg_modes: f64,
    pub max_modes: usize,
    pub num_adaptations: usize,
    pub num_expansions: usize,
    pub num_prunes: usize,
    pub total_mode_updates: usize,
    pub estimator_time_ns: u64,
    pub projection_time_ns: u64,
    pub m_history: Vec<Vec<f64>>,
}

/// Error-Adaptive Dynamic Memory Solver (AdaMem-FDE).
pub struct AdaptiveSOEFDESolver {
    pub beta: f64,
    pub tol: f64,
    pub k_init: usize,
    pub k_min: usize,
    pub k_max: usize,
    pub delta_k: usize,
    pub prune_ratio: f64,
    pub patience: usize,
    pub estimator_mode: String,
    pub transition_mode: String,
    pub grace_steps: usize,
    pub expand_cooldown: usize,
    pub prune_cooldown: usize,
    pub check_stride: usize,
    pub profile_overhead: bool,
}

impl AdaptiveSOEFDESolver {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        beta: f64,
        tol: f64,
        k_init: usize,
        k_min: usize,
        k_max: usize,
        delta_k: usize,
        prune_ratio: f64,
        patience: usize,
    ) -> Self {
        Self {
            beta,
            tol,
            k_init,
            k_min,
            k_max,
            delta_k,
            prune_ratio,
            patience,
            estimator_mode: "projected".to_string(),
            transition_mode: "projection".to_string(),
            grace_steps: 3,
            expand_cooldown: 6,
            prune_cooldown: 8,
            check_stride: 1,
            profile_overhead: false,
        }
    }

    pub fn with_estimator(
        mut self,
        estimator_mode: &str,
        grace_steps: usize,
        expand_cooldown: usize,
        prune_cooldown: usize,
    ) -> Self {
        self.estimator_mode = estimator_mode.to_string();
        self.grace_steps = grace_steps;
        self.expand_cooldown = expand_cooldown;
        self.prune_cooldown = prune_cooldown;
        self
    }

    pub fn with_transition_and_profile(
        mut self,
        transition_mode: &str,
        profile_overhead: bool,
        check_stride: usize,
    ) -> Self {
        self.transition_mode = transition_mode.to_string();
        self.profile_overhead = profile_overhead;
        self.check_stride = check_stride.max(1);
        self
    }

    pub fn solve<F: VectorField>(
        &self,
        f: &F,
        z0: &[f64],
        t_grid: &[f64],
        store_m_history: bool,
    ) -> SolverSolution {
        let n_steps = t_grid.len() - 1;
        let d = z0.len();

        let mut dt_min = f64::INFINITY;
        for n in 0..n_steps {
            let dt = t_grid[n + 1] - t_grid[n];
            if dt < dt_min {
                dt_min = dt;
            }
        }
        let dt0 = t_grid[1] - t_grid[0];
        let is_uniform = (0..n_steps).all(|n| ((t_grid[n + 1] - t_grid[n]) - dt0).abs() <= 1e-7 + 1e-4 * dt0.abs());
        let t_span = t_grid[n_steps] - t_grid[0];
        let gamma_factor = 1.0 / gamma(self.beta);

        let mut controller = MemoryErrorController::new(
            self.beta,
            dt_min,
            t_span,
            self.tol,
            self.k_init,
            self.k_min,
            self.k_max,
            self.delta_k,
            self.prune_ratio,
            self.patience,
            4,
        )
        .with_estimator(
            &self.estimator_mode,
            self.grace_steps,
            self.expand_cooldown,
            self.prune_cooldown,
        )
        .with_transition_and_profile(&self.transition_mode, self.profile_overhead, self.check_stride);
        controller.init_shadow(d);
        let mut total_mode_updates: usize = 0;

        let mut z = vec![0.0; (n_steps + 1) * d];
        z[..d].copy_from_slice(z0);

        let mut m = vec![0.0; d * controller.current_k];
        let mut m_history = if store_m_history {
            Vec::with_capacity(n_steps + 1)
        } else {
            Vec::new()
        };

        let mut e_vec = vec![0.0; controller.current_k];
        let mut p1_vec = vec![0.0; controller.current_k];
        let mut p2_vec = vec![0.0; controller.current_k];
        compute_etd_operators_into(&controller.current_soe.lambdas, dt0, &mut e_vec, &mut p1_vec, &mut p2_vec);

        let mut m_pred = vec![0.0; d * controller.current_k];
        let mut f_curr = vec![0.0; d];
        let mut f_pred = vec![0.0; d];
        let mut z_pred = vec![0.0; d];

        for n in 0..n_steps {
            let t_curr = t_grid[n];
            let t_next = t_grid[n + 1];
            let dt_n = t_next - t_curr;

            let z_n = &z[n * d..(n + 1) * d];
            let (m_adapted, ev) = controller.step_adaptation(n, t_curr, m, Some(z_n));
            m = m_adapted;
            if store_m_history {
                m_history.push(m.clone());
            }

            let k = controller.current_k;
            total_mode_updates += d * k;
            if ev.is_some() || !is_uniform {
                e_vec.resize(k, 0.0);
                p1_vec.resize(k, 0.0);
                p2_vec.resize(k, 0.0);
                m_pred.resize(d * k, 0.0);
                compute_etd_operators_into(&controller.current_soe.lambdas, dt_n, &mut e_vec, &mut p1_vec, &mut p2_vec);
            }

            let w = &controller.current_soe.weights;
            f.eval(z_n, t_curr, &mut f_curr);

            // Stage 1: Predictor
            for i in 0..d {
                let fc = f_curr[i];
                let mut sum_w = 0.0;
                for j in 0..k {
                    let idx = i * k + j;
                    let mp = e_vec[j] * m[idx] + dt_n * p1_vec[j] * fc;
                    m_pred[idx] = mp;
                    sum_w += w[j] * mp;
                }
                z_pred[i] = z0[i] + gamma_factor * sum_w;
            }

            f.eval(&z_pred, t_next, &mut f_pred);

            // Stage 2: Corrector
            let z_next = &mut z[(n + 1) * d..(n + 2) * d];
            for i in 0..d {
                let df = f_pred[i] - f_curr[i];
                let mut sum_w = 0.0;
                for j in 0..k {
                    let idx = i * k + j;
                    let m_val = m_pred[idx] + dt_n * p2_vec[j] * df;
                    m[idx] = m_val;
                    sum_w += w[j] * m_val;
                }
                z_next[i] = z0[i] + gamma_factor * sum_w;
            }
            if self.profile_overhead {
                let t0 = std::time::Instant::now();
                controller.update_shadow_step(&f_curr, &f_pred, dt_n);
                controller.estimator_time_ns += t0.elapsed().as_nanos() as u64;
            } else {
                controller.update_shadow_step(&f_curr, &f_pred, dt_n);
            }
        }

        controller.active_modes_history.push(controller.current_k);
        if store_m_history {
            m_history.push(m.clone());
        }

        let avg_modes = controller.average_modes();
        let max_modes = controller.max_modes();
        let num_adaptations = controller.events.len();

        SolverSolution {
            z,
            d,
            n_steps,
            m_final: m,
            events: controller.events,
            modes_history: controller.active_modes_history,
            avg_modes,
            max_modes,
            num_adaptations,
            num_expansions: controller.num_expansions,
            num_prunes: controller.num_prunes,
            total_mode_updates,
            estimator_time_ns: controller.estimator_time_ns,
            projection_time_ns: controller.projection_time_ns,
            m_history,
        }
    }
}

/// Incommensurate Multi-Order SOE FDE Solver.
pub struct IncommensurateSOEFDESolver {
    pub beta_vec: Vec<f64>,
    pub num_modes: usize,
    pub lambdas: Vec<f64>,      // (d, K)
    pub weights: Vec<f64>,      // (d, K)
    pub gamma_factors: Vec<f64>,// (d,)
}

impl IncommensurateSOEFDESolver {
    pub fn new(beta_vec: Vec<f64>, num_modes: usize) -> Self {
        assert!(!beta_vec.is_empty());
        for &b in &beta_vec {
            assert!(b > 0.0 && b <= 1.0, "Each beta_i must be in (0, 1]");
        }
        Self {
            beta_vec,
            num_modes,
            lambdas: Vec::new(),
            weights: Vec::new(),
            gamma_factors: Vec::new(),
        }
    }

    pub fn ensure_weights(&mut self, dt: f64, t_horizon: f64) {
        if !self.lambdas.is_empty() {
            return;
        }
        let d = self.beta_vec.len();
        let gen = DyadicSOEGenerator::new(4);
        let mut lams = Vec::with_capacity(d * self.num_modes);
        let mut wts = Vec::with_capacity(d * self.num_modes);
        let mut gams = Vec::with_capacity(d);

        let mut actual_k = self.num_modes;
        for &b in &self.beta_vec {
            let soe = gen.generate(b, dt, t_horizon, 1e-4, Some(self.num_modes));
            actual_k = soe.num_modes;
            lams.extend_from_slice(&soe.lambdas);
            wts.extend_from_slice(&soe.weights);
            gams.push(1.0 / gamma(b));
        }
        self.num_modes = actual_k;
        self.lambdas = lams;
        self.weights = wts;
        self.gamma_factors = gams;
    }

    pub fn solve<F: VectorField>(
        &mut self,
        f: &F,
        z0: &[f64],
        t_grid: &[f64],
    ) -> Vec<f64> {
        let d = self.beta_vec.len();
        assert_eq!(z0.len(), d);
        let n_steps = t_grid.len() - 1;
        let mut dt_min = f64::INFINITY;
        for n in 0..n_steps {
            let dt = t_grid[n + 1] - t_grid[n];
            if dt < dt_min {
                dt_min = dt;
            }
        }
        let t_span = t_grid[n_steps] - t_grid[0];
        self.ensure_weights(dt_min, t_span);

        let k = self.num_modes;
        let mut z = vec![0.0; (n_steps + 1) * d];
        z[..d].copy_from_slice(z0);

        let mut m = vec![0.0; d * k];
        let mut m_pred = vec![0.0; d * k];
        let mut f_curr = vec![0.0; d];
        let mut f_pred = vec![0.0; d];
        let mut z_pred = vec![0.0; d];

        let mut e_mat = vec![0.0; d * k];
        let mut p1_mat = vec![0.0; d * k];
        let mut p2_mat = vec![0.0; d * k];

        let dt0 = t_grid[1] - t_grid[0];
        let is_uniform = (0..n_steps).all(|n| ((t_grid[n + 1] - t_grid[n]) - dt0).abs() <= 1e-7 + 1e-4 * dt0.abs());
        if is_uniform {
            compute_etd_operators_into(&self.lambdas, dt0, &mut e_mat, &mut p1_mat, &mut p2_mat);
        }

        for n in 0..n_steps {
            let t_curr = t_grid[n];
            let t_next = t_grid[n + 1];
            let dt_n = t_next - t_curr;

            if !is_uniform {
                compute_etd_operators_into(&self.lambdas, dt_n, &mut e_mat, &mut p1_mat, &mut p2_mat);
            }

            let z_n = &z[n * d..(n + 1) * d];
            f.eval(z_n, t_curr, &mut f_curr);

            for i in 0..d {
                let fc = f_curr[i];
                let mut sum_w = 0.0;
                for j in 0..k {
                    let idx = i * k + j;
                    let mp = e_mat[idx] * m[idx] + dt_n * p1_mat[idx] * fc;
                    m_pred[idx] = mp;
                    sum_w += self.weights[idx] * mp;
                }
                z_pred[i] = z0[i] + self.gamma_factors[i] * sum_w;
            }

            f.eval(&z_pred, t_next, &mut f_pred);

            let z_next = &mut z[(n + 1) * d..(n + 2) * d];
            for i in 0..d {
                let df = f_pred[i] - f_curr[i];
                let mut sum_w = 0.0;
                for j in 0..k {
                    let idx = i * k + j;
                    let m_val = m_pred[idx] + dt_n * p2_mat[idx] * df;
                    m[idx] = m_val;
                    sum_w += self.weights[idx] * m_val;
                }
                z_next[i] = z0[i] + self.gamma_factors[i] * sum_w;
            }
        }

        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::mittag_leffler_slice;
    use crate::systems::MittagLefflerDecay;

    #[test]
    fn test_adaptive_solver_vs_mittag_leffler() {
        let beta = 0.7;
        let decay = 1.2;
        let n_steps = 150;
        let t_end = 3.0;
        let t_grid: Vec<f64> = (0..=n_steps)
            .map(|i| t_end * (i as f64) / (n_steps as f64))
            .collect();
        let z0 = [1.0];
        let sys = MittagLefflerDecay { decay_rate: decay };

        let solver = AdaptiveSOEFDESolver::new(beta, 5e-4, 8, 4, 32, 4, 0.05, 3);
        let sol = solver.solve(&sys, &z0, &t_grid, false);

        let args: Vec<f64> = t_grid.iter().map(|&t| -decay * t.powf(beta)).collect();
        let exact = mittag_leffler_slice(beta, 1.0, &args, 1e-14, 150);

        let err_sq: f64 = sol.z.iter().zip(exact.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        let norm_sq: f64 = exact.iter().map(|b| b.powi(2)).sum();
        let rel_err = (err_sq / norm_sq).sqrt();
        assert!(rel_err < 0.03, "Adaptive error {rel_err} too high");
    }
}
