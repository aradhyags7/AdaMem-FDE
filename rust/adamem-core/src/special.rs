//! Special functions for fractional calculus: Gamma, Digamma, and Mittag-Leffler.

use std::f64::consts::PI;

/// Lanczos coefficients for g = 7, n = 9 (double precision ~15 digits).
const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFS: [f64; 9] = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
];

/// Evaluates Euler's Gamma function \Gamma(z) for real inputs using Lanczos approximation
/// with Euler's reflection formula for z < 0.5.
pub fn gamma(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    // Poles at 0, -1, -2, ...
    if z <= 0.0 && (z - z.round()).abs() < 1e-15 {
        return f64::INFINITY;
    }
    if z < 0.5 {
        return PI / ((PI * z).sin() * gamma(1.0 - z));
    }
    let z_adj = z - 1.0;
    let mut x = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        x += c / (z_adj + i as f64);
    }
    let t = z_adj + LANCZOS_G + 0.5;
    (2.0 * PI).sqrt() * t.powf(z_adj + 0.5) * (-t).exp() * x
}

/// Evaluates the digamma function \psi(x) = d/dx ln(\Gamma(x)) for x > 0 (and non-integer negative x).
pub fn digamma(mut x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 && (x - x.round()).abs() < 1e-15 {
        return f64::NAN;
    }
    let mut result = 0.0;
    if x < 0.0 {
        result -= PI / (PI * x).tan();
        x = 1.0 - x;
    }
    // Shift argument up via \psi(x) = \psi(x+1) - 1/x until x >= 10
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    // Asymptotic expansion for x >= 10
    let inv_x = 1.0 / x;
    let inv_x2 = inv_x * inv_x;
    result += x.ln()
        - 0.5 * inv_x
        - inv_x2
            * (1.0 / 12.0
                - inv_x2
                    * (1.0 / 120.0
                        - inv_x2 * (1.0 / 252.0 - inv_x2 * (1.0 / 240.0 - inv_x2 / 132.0))));
    result
}

/// Computes the two-parameter Mittag-Leffler function E_{\alpha, \beta}(z) for real z.
pub fn mittag_leffler_scalar(alpha: f64, beta: f64, z: f64, tol: f64, max_terms: usize) -> f64 {
    if (alpha - 1.0).abs() < 1e-12 && (beta - 1.0).abs() < 1e-12 {
        return z.exp();
    }

    let r_cutoff = 18.0;
    if z.abs() <= r_cutoff {
        let mut acc = 0.0;
        for k in 0..max_terms {
            let gamma_val = gamma(alpha * (k as f64) + beta);
            if !gamma_val.is_finite() || gamma_val == 0.0 {
                continue;
            }
            let term = z.powi(k as i32) / gamma_val;
            acc += term;
            if term.abs() < tol && k > 5 {
                break;
            }
        }
        acc
    } else if z < -r_cutoff {
        let mut acc = 0.0;
        for k in 1..20 {
            let gamma_val = gamma(beta - alpha * (k as f64));
            if !gamma_val.is_finite() || gamma_val == 0.0 {
                continue;
            }
            let term = -(z.powi(-(k as i32))) / gamma_val;
            acc += term;
            if term.abs() < tol {
                break;
            }
        }
        acc
    } else {
        let mut acc = 0.0;
        for k in 0..(max_terms * 2) {
            let gamma_val = gamma(alpha * (k as f64) + beta);
            if !gamma_val.is_finite() || gamma_val == 0.0 {
                continue;
            }
            let term = z.powi(k as i32) / gamma_val;
            acc += term;
            if term.abs() < tol && k > 10 {
                break;
            }
        }
        acc
    }
}

/// Vectorized evaluation of Mittag-Leffler E_{\alpha, \beta}(z_i).
pub fn mittag_leffler_slice(
    alpha: f64,
    beta: f64,
    z: &[f64],
    tol: f64,
    max_terms: usize,
) -> Vec<f64> {
    z.iter()
        .map(|&zi| mittag_leffler_scalar(alpha, beta, zi, tol, max_terms))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gamma_known_values() {
        assert!((gamma(1.0) - 1.0).abs() < 1e-14);
        assert!((gamma(5.0) - 24.0).abs() < 1e-12);
        assert!((gamma(0.5) - PI.sqrt()).abs() < 1e-14);
        // Gamma(0.7) approx 1.2980553326475578
        assert!((gamma(0.7) - 1.2980553326475578).abs() < 1e-13);
    }

    #[test]
    fn test_digamma_known_values() {
        // -Euler-Mascheroni at x=1
        assert!((digamma(1.0) + 0.5772156649015329).abs() < 1e-13);
        assert!((digamma(0.5) - (-0.5772156649015329 - 2.0 * 2.0_f64.ln())).abs() < 1e-13);
    }

    #[test]
    fn test_mittag_leffler_identity() {
        assert!((mittag_leffler_scalar(1.0, 1.0, -1.5, 1e-14, 150) - (-1.5_f64).exp()).abs() < 1e-14);
        // E_{0.5, 1}(-x) = erfcx(x) at x=0 -> 1.0
        assert!((mittag_leffler_scalar(0.5, 1.0, 0.0, 1e-14, 150) - 1.0).abs() < 1e-14);
    }
}
