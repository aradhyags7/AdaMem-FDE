//! Dyadic Contour Quadrature for Sum-of-Exponentials (SOE) Kernel Approximation.

use std::f64::consts::PI;

use crate::special::gamma;

/// Stores SOE nodes, weights, and kernel metadata.
#[derive(Clone, Debug)]
pub struct SOEWeights {
    pub lambdas: Vec<f64>,
    pub weights: Vec<f64>,
    pub beta: f64,
    pub delta_t: f64,
    pub t_horizon: f64,
    pub num_modes: usize,
}

/// Computes n-point Gauss-Legendre nodes and weights on [-1, 1] using Newton-Raphson.
pub fn gauss_legendre(order: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(order >= 1, "Gauss-Legendre order must be >= 1");
    let mut nodes = vec![0.0; order];
    let mut weights = vec![0.0; order];

    let m = (order + 1) / 2;
    let n_f = order as f64;

    for i in 0..m {
        let mut z = (PI * ((i as f64) + 0.75) / (n_f + 0.5)).cos();
        let mut pp = 0.0;

        for _ in 0..100 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=order {
                let jf = j as f64;
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
            }
            pp = n_f * (z * p1 - p2) / (z * z - 1.0);
            let z1 = z;
            z = z1 - p1 / pp;
            if (z - z1).abs() <= 1e-15 {
                break;
            }
        }

        nodes[i] = -z;
        nodes[order - 1 - i] = z;
        let w = 2.0 / ((1.0 - z * z) * pp * pp);
        weights[i] = w;
        weights[order - 1 - i] = w;
    }

    (nodes, weights)
}

/// Generates Sum-of-Exponentials parameters for fractional kernel s^{\beta - 1}.
#[derive(Clone, Debug)]
pub struct DyadicSOEGenerator {
    pub gl_order: usize,
    gl_nodes: Vec<f64>,
    gl_weights: Vec<f64>,
}

impl DyadicSOEGenerator {
    pub fn new(gl_order: usize) -> Self {
        let (gl_nodes, gl_weights) = gauss_legendre(gl_order);
        Self {
            gl_order,
            gl_nodes,
            gl_weights,
        }
    }

    /// Computes poles \lambda_k and weights w_k such that
    /// \sum_{k=1}^K w_k e^{-\lambda_k s} \approx s^{\beta - 1} for s \in [\delta t, T].
    pub fn generate(
        &self,
        beta: f64,
        delta_t: f64,
        t_horizon: f64,
        tol: f64,
        num_modes: Option<usize>,
    ) -> SOEWeights {
        let g = 1.0 - beta;
        assert!(g > 0.0 && g < 1.0, "Expected 0 < beta < 1, got beta={beta}");
        assert!(
            delta_t > 0.0 && t_horizon > delta_t,
            "Invalid interval [{delta_t}, {t_horizon}]"
        );

        let u_min = ((g * tol).powf(1.0 / g) / t_horizon).max(1e-15).ln();
        let u_max = ((1.0 / tol.max(1e-12)).ln() / delta_t).max(1.0).ln();

        let n_sub = if let Some(k) = num_modes {
            1.max(k / self.gl_order)
        } else {
            let interval_width = u_max - u_min;
            2.max((interval_width / 1.5).ceil() as usize)
        };

        let mut u_points = Vec::with_capacity(n_sub * self.gl_order);
        let mut w_points = Vec::with_capacity(n_sub * self.gl_order);
        let step = (u_max - u_min) / (n_sub as f64);

        for i in 0..n_sub {
            let a = u_min + (i as f64) * step;
            let b = u_min + ((i + 1) as f64) * step;
            let mid = 0.5 * (b + a);
            let half = 0.5 * (b - a);
            for j in 0..self.gl_order {
                u_points.push(mid + half * self.gl_nodes[j]);
                w_points.push(half * self.gl_weights[j]);
            }
        }

        let gamma_factor = 1.0 / gamma(g);
        let mut lambdas: Vec<f64> = u_points.iter().map(|&u| u.exp()).collect();
        let mut weights: Vec<f64> = u_points
            .iter()
            .zip(w_points.iter())
            .map(|(&u, &w)| gamma_factor * w * (g * u).exp())
            .collect();

        if let Some(target_k) = num_modes {
            if lambdas.len() > target_k && target_k > 0 {
                let len_orig = lambdas.len();
                let mut new_lambdas = Vec::with_capacity(target_k);
                let mut new_weights = Vec::with_capacity(target_k);
                let scale = (len_orig as f64) / (target_k as f64);
                for idx_i in 0..target_k {
                    let pos = if target_k == 1 {
                        0.0
                    } else {
                        (idx_i as f64) * ((len_orig - 1) as f64) / ((target_k - 1) as f64)
                    };
                    let idx = pos.round() as usize;
                    new_lambdas.push(lambdas[idx]);
                    new_weights.push(weights[idx] * scale);
                }
                lambdas = new_lambdas;
                weights = new_weights;
            }
        }

        let k_actual = lambdas.len();
        SOEWeights {
            lambdas,
            weights,
            beta,
            delta_t,
            t_horizon,
            num_modes: k_actual,
        }
    }

    /// Evaluates SOE kernel approximation K_SOE(s) = \sum_k w_k exp(-\lambda_k s).
    pub fn evaluate_kernel(s: &[f64], soe: &SOEWeights) -> Vec<f64> {
        s.iter()
            .map(|&si| {
                soe.lambdas
                    .iter()
                    .zip(soe.weights.iter())
                    .map(|(&lam, &w)| w * (-lam * si).exp())
                    .sum()
            })
            .collect()
    }

    /// Evaluates exact kernel s^{\beta - 1}.
    pub fn evaluate_exact_kernel(s: &[f64], beta: f64) -> Vec<f64> {
        s.iter().map(|&si| si.powf(beta - 1.0)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soe_positivity_and_accuracy() {
        let gen = DyadicSOEGenerator::new(4);
        let beta = 0.6;
        let delta_t = 0.05;
        let t_horizon = 10.0;
        let tol = 1e-3;
        let soe = gen.generate(beta, delta_t, t_horizon, tol, None);

        assert!(soe.num_modes > 0);
        assert!(soe.lambdas.iter().all(|&l| l > 0.0));
        assert!(soe.weights.iter().all(|&w| w > 0.0));

        // Sample 50 log-spaced points in [delta_t, T]
        let mut s_vals = Vec::with_capacity(50);
        for i in 0..50 {
            let frac = (i as f64) / 49.0;
            s_vals.push(delta_t * (t_horizon / delta_t).powf(frac));
        }
        let approx = DyadicSOEGenerator::evaluate_kernel(&s_vals, &soe);
        let exact = DyadicSOEGenerator::evaluate_exact_kernel(&s_vals, beta);

        let max_rel = approx
            .iter()
            .zip(exact.iter())
            .map(|(&a, &e)| (a - e).abs() / e)
            .fold(0.0_f64, f64::max);
        assert!(max_rel < 0.05, "Relative error {max_rel} exceeded bound");
    }
}
