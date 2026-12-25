//! State transition operators and adjoint jump maps for dynamic memory adaptation.
//!
//! Computes the optimal least-squares projection matrix R: R^{K^-} -> R^{K^+}:
//!     G_{k, l} = 1 / (\lambda_k^- + \lambda_l^-)
//!     H_{j, k} = 1 / (\lambda_j^+ + \lambda_k^-)
//!     R = H (G + \sigma I)^{-1}

/// Solves A X = B where A is n x n and B is n x m (both row-major) using Gaussian elimination
/// with partial pivoting. Returns X (n x m, row-major).
fn solve_linear_system(n: usize, m: usize, a_in: &[f64], b_in: &[f64]) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for col in 0..n {
        // Find pivot row
        let mut pivot_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_val {
                max_val = val;
                pivot_row = row;
            }
        }

        if pivot_row != col {
            for j in col..n {
                a.swap(col * n + j, pivot_row * n + j);
            }
            for j in 0..m {
                b.swap(col * m + j, pivot_row * m + j);
            }
        }

        let diag = a[col * n + col];
        assert!(diag.abs() > 1e-18, "Singular matrix in Cauchy-Gram projection");

        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for j in (col + 1)..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            for j in 0..m {
                b[row * m + j] -= factor * b[col * m + j];
            }
        }
    }

    // Back substitution
    let mut x = vec![0.0; n * m];
    for row in (0..n).rev() {
        let diag = a[row * n + row];
        for j in 0..m {
            let mut sum = b[row * m + j];
            for col in (row + 1)..n {
                sum -= a[row * n + col] * x[col * m + j];
            }
            x[row * m + j] = sum / diag;
        }
    }
    x
}

/// Computes R of shape (K_new, K_old) stored row-major.
/// Note: G_reg is symmetric so solving G_reg * R^T = H^T gives R^T of shape (K_old, K_new),
/// which we transpose back to row-major (K_new, K_old).
pub fn compute_projection_matrix(
    lambdas_old: &[f64],
    lambdas_new: &[f64],
    regularization: f64,
) -> Vec<f64> {
    let k_old = lambdas_old.len();
    let k_new = lambdas_new.len();

    // G_reg: k_old x k_old
    let mut g_reg = vec![0.0; k_old * k_old];
    for k in 0..k_old {
        for l in 0..k_old {
            let mut val = 1.0 / (lambdas_old[k] + lambdas_old[l]);
            if k == l {
                val += regularization;
            }
            g_reg[k * k_old + l] = val;
        }
    }

    // H^T: k_old x k_new where (H^T)_{k, j} = H_{j, k} = 1 / (\lambda_j^+ + \lambda_k^-)
    let mut h_t = vec![0.0; k_old * k_new];
    for k in 0..k_old {
        for j in 0..k_new {
            h_t[k * k_new + j] = 1.0 / (lambdas_new[j] + lambdas_old[k]);
        }
    }

    // Solve G_reg * R^T = H^T -> r_t shape (k_old, k_new)
    let r_t = solve_linear_system(k_old, k_new, &g_reg, &h_t);

    // Transpose R^T (k_old, k_new) -> R (k_new, k_old)
    let mut r = vec![0.0; k_new * k_old];
    for j in 0..k_new {
        for k in 0..k_old {
            r[j * k_old + k] = r_t[k * k_new + j];
        }
    }
    r
}

/// Applies forward memory state transition: m^+ = R m^-.
/// `m_old` is batched with shape (batch, k_old) flattened row-major; returns (batch, k_new).
pub fn apply_state_transition(m_old: &[f64], r: &[f64], k_old: usize, k_new: usize) -> Vec<f64> {
    assert_eq!(m_old.len() % k_old, 0);
    assert_eq!(r.len(), k_new * k_old);
    let batch = m_old.len() / k_old;
    let mut m_new = vec![0.0; batch * k_new];

    for b in 0..batch {
        let m_row = &m_old[b * k_old..(b + 1) * k_old];
        let out_row = &mut m_new[b * k_new..(b + 1) * k_new];
        for j in 0..k_new {
            let r_row = &r[j * k_old..(j + 1) * k_old];
            let mut acc = 0.0;
            for k in 0..k_old {
                acc += r_row[k] * m_row[k];
            }
            out_row[j] = acc;
        }
    }
    m_new
}

/// Applies backward adjoint transition: \lambda^- = R^T \lambda^+.
/// `lambda_new` is batched with shape (batch, k_new) flattened row-major; returns (batch, k_old).
pub fn apply_adjoint_transition(
    lambda_new: &[f64],
    r: &[f64],
    k_old: usize,
    k_new: usize,
) -> Vec<f64> {
    assert_eq!(lambda_new.len() % k_new, 0);
    assert_eq!(r.len(), k_new * k_old);
    let batch = lambda_new.len() / k_new;
    let mut lambda_old = vec![0.0; batch * k_old];

    for b in 0..batch {
        let l_row = &lambda_new[b * k_new..(b + 1) * k_new];
        let out_row = &mut lambda_old[b * k_old..(b + 1) * k_old];
        for j in 0..k_new {
            let l_val = l_row[j];
            let r_row = &r[j * k_old..(j + 1) * k_old];
            for k in 0..k_old {
                out_row[k] += l_val * r_row[k];
            }
        }
    }
    lambda_old
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dyadic_quadrature::DyadicSOEGenerator;

    #[test]
    fn test_adjoint_duality_identity() {
        let gen = DyadicSOEGenerator::new(4);
        let soe_old = gen.generate(0.75, 0.01, 5.0, 1e-4, Some(10));
        let soe_new = gen.generate(0.75, 0.01, 5.0, 1e-4, Some(18));
        let k_old = soe_old.num_modes;
        let k_new = soe_new.num_modes;

        let r = compute_projection_matrix(&soe_old.lambdas, &soe_new.lambdas, 1e-8);
        assert_eq!(r.len(), k_new * k_old);

        let m_old: Vec<f64> = (0..k_old).map(|i| ((i as f64) * 0.7 - 2.0).sin()).collect();
        let lam_new: Vec<f64> = (0..k_new).map(|i| ((i as f64) * 1.1 + 0.5).cos()).collect();

        let m_new = apply_state_transition(&m_old, &r, k_old, k_new);
        let lam_old = apply_adjoint_transition(&lam_new, &r, k_old, k_new);

        let ip_new: f64 = lam_new.iter().zip(m_new.iter()).map(|(a, b)| a * b).sum();
        let ip_old: f64 = lam_old.iter().zip(m_old.iter()).map(|(a, b)| a * b).sum();
        assert!((ip_new - ip_old).abs() < 1e-12);
    }

    #[test]
    fn test_identity_projection() {
        let gen = DyadicSOEGenerator::new(4);
        let soe = gen.generate(0.7, 0.01, 5.0, 1e-4, Some(12));
        let k = soe.num_modes;
        let r = compute_projection_matrix(&soe.lambdas, &soe.lambdas, 1e-10);
        for i in 0..k {
            for j in 0..k {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((r[i * k + j] - expected).abs() < 1e-4);
            }
        }
    }
}
