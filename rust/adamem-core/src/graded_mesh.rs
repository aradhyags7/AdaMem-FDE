//! Graded Temporal Mesh Generation for Caputo Fractional Differential Equations.

/// Computes optimal grading exponent r = (2 - beta) / beta for Caputo singularity quenching.
pub fn optimal_grading_exponent(beta: f64) -> Result<f64, String> {
    if !(beta > 0.0 && beta <= 1.0) {
        return Err(format!("beta must be in (0, 1], got {beta}"));
    }
    Ok((2.0 - beta) / beta)
}

/// Generates a graded time grid t_n = T * (n / N)^r on [0, T] of length N + 1.
pub fn generate_graded_mesh(
    t_horizon: f64,
    n_intervals: usize,
    beta: f64,
    r_opt: Option<f64>,
) -> Result<Vec<f64>, String> {
    if n_intervals < 1 {
        return Err(format!("N must be >= 1, got {n_intervals}"));
    }
    if t_horizon <= 0.0 {
        return Err(format!("T must be > 0, got {t_horizon}"));
    }
    let r = match r_opt {
        Some(rv) => {
            if rv < 1.0 {
                return Err(format!("Grading exponent r must be >= 1.0, got {rv}"));
            }
            rv
        }
        None => optimal_grading_exponent(beta)?,
    };

    let n_f = n_intervals as f64;
    let mut t_grid = Vec::with_capacity(n_intervals + 1);
    for n in 0..=n_intervals {
        t_grid.push(t_horizon * ((n as f64) / n_f).powf(r));
    }
    t_grid[0] = 0.0;
    t_grid[n_intervals] = t_horizon;
    Ok(t_grid)
}

/// Mesh geometry summary metrics.
#[derive(Clone, Debug)]
pub struct MeshCharacteristics {
    pub n_intervals: usize,
    pub dt_min: f64,
    pub dt_max: f64,
    pub ratio: f64,
    pub is_uniform: bool,
}

/// Analyzes step size variation and singularity resolution on a grid.
pub fn analyze_mesh_characteristics(t_grid: &[f64]) -> MeshCharacteristics {
    let n = t_grid.len() - 1;
    let mut dt_min = f64::INFINITY;
    let mut dt_max = 0.0_f64;
    let dt0 = t_grid[1] - t_grid[0];
    let mut is_uniform = true;

    for i in 0..n {
        let dt = t_grid[i + 1] - t_grid[i];
        if dt < dt_min {
            dt_min = dt;
        }
        if dt > dt_max {
            dt_max = dt;
        }
        if (dt - dt0).abs() > 1e-7 + 1e-4 * dt0.abs() {
            is_uniform = false;
        }
    }

    MeshCharacteristics {
        n_intervals: n,
        dt_min,
        dt_max,
        ratio: dt_max / dt_min.max(1e-15),
        is_uniform,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graded_mesh_basic() {
        assert!((optimal_grading_exponent(1.0).unwrap() - 1.0).abs() < 1e-14);
        assert!((optimal_grading_exponent(0.5).unwrap() - 3.0).abs() < 1e-14);
        assert!(optimal_grading_exponent(0.0).is_err());

        let grid = generate_graded_mesh(2.0, 100, 0.7, None).unwrap();
        assert_eq!(grid.len(), 101);
        assert_eq!(grid[0], 0.0);
        assert_eq!(grid[100], 2.0);

        let chars = analyze_mesh_characteristics(&grid);
        assert!(!chars.is_uniform);
        assert!(chars.ratio > 10.0);
    }
}
