use adamem_core::controller::MemoryErrorController;
use adamem_core::dyadic_quadrature::{DyadicSOEGenerator, SOEWeights};
use adamem_core::graded_mesh::{generate_graded_mesh as rs_generate_graded_mesh, optimal_grading_exponent};
use adamem_core::projection::{
    apply_adjoint_transition as rs_apply_adjoint_transition,
    apply_state_transition as rs_apply_state_transition,
    compute_projection_matrix_with_horizon as rs_compute_projection_matrix_with_horizon,
};
use adamem_core::hybrid_soe::{
    solve_cost_aware_hybrid as rs_solve_cost_aware_hybrid,
    solve_mclean_pure_soe as rs_solve_mclean_pure_soe,
    HybridLocalDistantSolver,
};
use adamem_core::multirate_soe::MultirateHybridSolver;
use adamem_core::solvers::{
    compute_etd_operators_into, AdaptiveSOEFDESolver, FixedSOEFDESolver, FullHistoryFDESolver,
    IncommensurateSOEFDESolver,
};
use adamem_core::special::{digamma as rs_digamma, gamma as rs_gamma, mittag_leffler_slice};
use adamem_core::systems::{
    CoupledOscillatorRing, FractionalDuffing, FractionalFitzHughNagumo, FractionalLorenz,
    FractionalVanDerPol, MittagLefflerDecay, MultiscaleTransient, VectorField,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

enum BuiltinSystem {
    MittagLeffler(MittagLefflerDecay),
    Duffing(FractionalDuffing),
    VanDerPol(FractionalVanDerPol),
    Lorenz(FractionalLorenz),
    FitzHughNagumo(FractionalFitzHughNagumo),
    MultiscaleTransient(MultiscaleTransient),
    CoupledRing(CoupledOscillatorRing),
}

impl BuiltinSystem {
    fn from_name_and_params(name: &str, params: &Bound<'_, PyDict>) -> PyResult<Self> {
        let get_f64 = |key: &str, default: f64| -> PyResult<f64> {
            match params.get_item(key)? {
                Some(v) => v.extract::<f64>(),
                None => Ok(default),
            }
        };
        match name {
            "mittag_leffler" => Ok(BuiltinSystem::MittagLeffler(MittagLefflerDecay {
                decay_rate: get_f64("decay_rate", 1.0)?,
            })),
            "duffing" => Ok(BuiltinSystem::Duffing(FractionalDuffing {
                alpha: get_f64("alpha", -1.0)?,
                mu: get_f64("mu", 1.0)?,
                delta: get_f64("delta", 0.2)?,
                gamma: get_f64("gamma", 0.3)?,
                omega: get_f64("omega", 1.0)?,
            })),
            "van_der_pol" => Ok(BuiltinSystem::VanDerPol(FractionalVanDerPol {
                mu: get_f64("mu", 1.2)?,
            })),
            "lorenz" => Ok(BuiltinSystem::Lorenz(FractionalLorenz {
                sigma: get_f64("sigma", 10.0)?,
                rho: get_f64("rho", 28.0)?,
                beta_l: get_f64("beta_l", 8.0 / 3.0)?,
            })),
            "fitzhugh_nagumo" => Ok(BuiltinSystem::FitzHughNagumo(FractionalFitzHughNagumo {
                a: get_f64("a", 0.7)?,
                b: get_f64("b", 0.8)?,
                tau: get_f64("tau", 12.5)?,
                i_ext: get_f64("i_ext", 0.5)?,
            })),
            "multiscale_transient" => Ok(BuiltinSystem::MultiscaleTransient(MultiscaleTransient {
                decay_rate: get_f64("decay_rate", 0.5)?,
                burst_amp: get_f64("burst_amp", 4.0)?,
                burst_center: get_f64("burst_center", 2.5)?,
                burst_width: get_f64("burst_width", 0.35)?,
                burst_freq: get_f64("burst_freq", 18.0)?,
            })),
            "coupled_ring" => Ok(BuiltinSystem::CoupledRing(CoupledOscillatorRing {
                damping: get_f64("damping", 0.6)?,
                coupling: get_f64("coupling", 0.25)?,
                nonlin: get_f64("nonlin", 0.8)?,
            })),
            other => Err(PyValueError::new_err(format!("Unknown system: {other}"))),
        }
    }
}

impl VectorField for BuiltinSystem {
    #[inline]
    fn eval(&self, z: &[f64], t: f64, out: &mut [f64]) {
        match self {
            BuiltinSystem::MittagLeffler(s) => s.eval(z, t, out),
            BuiltinSystem::Duffing(s) => s.eval(z, t, out),
            BuiltinSystem::VanDerPol(s) => s.eval(z, t, out),
            BuiltinSystem::Lorenz(s) => s.eval(z, t, out),
            BuiltinSystem::FitzHughNagumo(s) => s.eval(z, t, out),
            BuiltinSystem::MultiscaleTransient(s) => s.eval(z, t, out),
            BuiltinSystem::CoupledRing(s) => s.eval(z, t, out),
        }
    }
}

#[pyfunction]
fn gamma(x: f64) -> f64 {
    rs_gamma(x)
}

#[pyfunction]
fn digamma(x: f64) -> f64 {
    rs_digamma(x)
}

#[pyfunction]
#[pyo3(signature = (alpha, beta=1.0, z=vec![0.0], tol=1e-14, max_terms=150))]
fn mittag_leffler<'py>(
    py: Python<'py>,
    alpha: f64,
    beta: f64,
    z: Vec<f64>,
    tol: f64,
    max_terms: usize,
) -> Bound<'py, PyArray1<f64>> {
    let out = mittag_leffler_slice(alpha, beta, &z, tol, max_terms);
    out.into_pyarray(py)
}

#[pyfunction]
#[pyo3(signature = (beta, delta_t, t_horizon, tol=1e-4, num_modes=None, gl_order=4))]
fn dyadic_generate<'py>(
    py: Python<'py>,
    beta: f64,
    delta_t: f64,
    t_horizon: f64,
    tol: f64,
    num_modes: Option<usize>,
    gl_order: usize,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let gen = DyadicSOEGenerator::new(gl_order);
    let soe = gen.generate(beta, delta_t, t_horizon, tol, num_modes);
    (soe.lambdas.into_pyarray(py), soe.weights.into_pyarray(py))
}

#[pyfunction]
fn evaluate_soe_kernel<'py>(
    py: Python<'py>,
    s: PyReadonlyArray1<'py, f64>,
    lambdas: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s_sl = s.as_slice()?;
    let lam_sl = lambdas.as_slice()?;
    let w_sl = weights.as_slice()?;
    let soe = SOEWeights {
        lambdas: lam_sl.to_vec(),
        weights: w_sl.to_vec(),
        beta: 0.5,
        delta_t: 0.01,
        t_horizon: 1.0,
        num_modes: lam_sl.len(),
    };
    let res = DyadicSOEGenerator::evaluate_kernel(s_sl, &soe);
    Ok(res.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (lambdas_old, lambdas_new, regularization=1e-8, horizon=None))]
fn compute_projection_matrix<'py>(
    py: Python<'py>,
    lambdas_old: PyReadonlyArray1<'py, f64>,
    lambdas_new: PyReadonlyArray1<'py, f64>,
    regularization: f64,
    horizon: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let old_sl = lambdas_old.as_slice()?;
    let new_sl = lambdas_new.as_slice()?;
    let k_old = old_sl.len();
    let k_new = new_sl.len();
    let r = rs_compute_projection_matrix_with_horizon(old_sl, new_sl, regularization, horizon);
    let arr = PyArray2::from_vec2(
        py,
        &(0..k_new)
            .map(|i| r[i * k_old..(i + 1) * k_old].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(arr)
}

#[pyfunction]
fn apply_state_transition<'py>(
    py: Python<'py>,
    m_old: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape_m = m_old.shape();
    let shape_r = r.shape();
    let batch = shape_m[0];
    let k_old = shape_m[1];
    let k_new = shape_r[0];
    if shape_r[1] != k_old {
        return Err(PyValueError::new_err("Incompatible shapes for state transition"));
    }
    let m_sl = m_old.as_slice()?;
    let r_sl = r.as_slice()?;
    let res = rs_apply_state_transition(m_sl, r_sl, k_old, k_new);
    let arr = PyArray2::from_vec2(
        py,
        &(0..batch)
            .map(|b| res[b * k_new..(b + 1) * k_new].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(arr)
}

#[pyfunction]
fn apply_adjoint_transition<'py>(
    py: Python<'py>,
    lambda_new: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape_l = lambda_new.shape();
    let shape_r = r.shape();
    let batch = shape_l[0];
    let k_new = shape_l[1];
    let k_old = shape_r[1];
    if shape_r[0] != k_new {
        return Err(PyValueError::new_err("Incompatible shapes for adjoint transition"));
    }
    let l_sl = lambda_new.as_slice()?;
    let r_sl = r.as_slice()?;
    let res = rs_apply_adjoint_transition(l_sl, r_sl, k_old, k_new);
    let arr = PyArray2::from_vec2(
        py,
        &(0..batch)
            .map(|b| res[b * k_old..(b + 1) * k_old].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(arr)
}

#[pyfunction]
fn compute_etd_operators<'py>(
    py: Python<'py>,
    lambdas: PyReadonlyArray1<'py, f64>,
    dt: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let lam_sl = lambdas.as_slice()?;
    let k = lam_sl.len();
    let mut e = vec![0.0; k];
    let mut p1 = vec![0.0; k];
    let mut p2 = vec![0.0; k];
    compute_etd_operators_into(lam_sl, dt, &mut e, &mut p1, &mut p2);
    Ok((e.into_pyarray(py), p1.into_pyarray(py), p2.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (t_horizon, n_intervals, beta, r=None))]
fn generate_graded_mesh<'py>(
    py: Python<'py>,
    t_horizon: f64,
    n_intervals: usize,
    beta: f64,
    r: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let grid = rs_generate_graded_mesh(t_horizon, n_intervals, beta, r)
        .map_err(PyValueError::new_err)?;
    Ok(grid.into_pyarray(py))
}

#[pyfunction]
fn get_optimal_grading_exponent(beta: f64) -> PyResult<f64> {
    optimal_grading_exponent(beta).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, z0, t_grid, tol=1e-4, k_init=12, k_min=4, k_max=48, delta_k=4, prune_ratio=0.05, patience=3, store_m_history=false, estimator_mode="projected", grace_steps=3, expand_cooldown=6, prune_cooldown=8, transition_mode="projection", profile_overhead=false, check_stride=1))]
#[allow(clippy::too_many_arguments)]
fn solve_system_adaptive<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    z0: PyReadonlyArray1<'py, f64>,
    t_grid: PyReadonlyArray1<'py, f64>,
    tol: f64,
    k_init: usize,
    k_min: usize,
    k_max: usize,
    delta_k: usize,
    prune_ratio: f64,
    patience: usize,
    store_m_history: bool,
    estimator_mode: &str,
    grace_steps: usize,
    expand_cooldown: usize,
    prune_cooldown: usize,
    transition_mode: &str,
    profile_overhead: bool,
    check_stride: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let t_sl = t_grid.as_slice()?;

    let solver = AdaptiveSOEFDESolver::new(
        beta,
        tol,
        k_init,
        k_min,
        k_max,
        delta_k,
        prune_ratio,
        patience,
    )
    .with_estimator(estimator_mode, grace_steps, expand_cooldown, prune_cooldown)
    .with_transition_and_profile(transition_mode, profile_overhead, check_stride);
    let sol = solver.solve(&sys, z0_sl, t_sl, store_m_history);

    let d = sol.d;
    let n_pts = sol.n_steps + 1;
    let z_arr = PyArray2::from_vec2(
        py,
        &(0..n_pts)
            .map(|r| sol.z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;

    let events_list = PyList::empty(py);
    for ev in &sol.events {
        let ev_dict = PyDict::new(py);
        ev_dict.set_item("step_idx", ev.step_idx)?;
        ev_dict.set_item("t", ev.t)?;
        ev_dict.set_item("k_old", ev.k_old)?;
        ev_dict.set_item("k_new", ev.k_new)?;
        ev_dict.set_item("error_est", ev.error_est)?;
        ev_dict.set_item("event_type", ev.event_type.as_str())?;
        let r_arr = PyArray2::from_vec2(
            py,
            &(0..ev.k_new)
                .map(|i| ev.r[i * ev.k_old..(i + 1) * ev.k_old].to_vec())
                .collect::<Vec<_>>(),
        )?;
        ev_dict.set_item("R", r_arr)?;
        events_list.append(ev_dict)?;
    }

    let out = PyDict::new(py);
    let k_final = if let Some(last_k) = sol.modes_history.last() {
        *last_k
    } else {
        1
    };
    let m_final_arr = PyArray2::from_vec2(
        py,
        &(0..d)
            .map(|r| sol.m_final[r * k_final..(r + 1) * k_final].to_vec())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("z", z_arr)?;
    out.set_item("m_final", m_final_arr)?;
    out.set_item("events", events_list)?;
    out.set_item("modes_history", sol.modes_history)?;
    out.set_item("avg_modes", sol.avg_modes)?;
    out.set_item("max_modes", sol.max_modes)?;
    out.set_item("num_adaptations", sol.num_adaptations)?;
    out.set_item("num_expansions", sol.num_expansions)?;
    out.set_item("num_prunes", sol.num_prunes)?;
    out.set_item("total_mode_updates", sol.total_mode_updates)?;
    out.set_item("estimator_time_ns", sol.estimator_time_ns)?;
    out.set_item("projection_time_ns", sol.projection_time_ns)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, num_modes, z0, t_grid, tol=1e-4))]
fn solve_system_fixed<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    num_modes: usize,
    z0: PyReadonlyArray1<'py, f64>,
    t_grid: PyReadonlyArray1<'py, f64>,
    tol: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let t_sl = t_grid.as_slice()?;
    let d = z0_sl.len();
    let n_pts = t_sl.len();

    let mut solver = FixedSOEFDESolver::new(beta, num_modes).with_tol(tol);
    let z = solver.solve(&sys, z0_sl, t_sl);

    let z_arr = PyArray2::from_vec2(
        py,
        &(0..n_pts)
            .map(|r| z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(z_arr)
}

#[pyfunction]
fn solve_system_full_history<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    z0: PyReadonlyArray1<'py, f64>,
    t_grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let t_sl = t_grid.as_slice()?;
    let d = z0_sl.len();
    let n_pts = t_sl.len();

    let solver = FullHistoryFDESolver::new(beta);
    let z = solver.solve(&sys, z0_sl, t_sl);

    let z_arr = PyArray2::from_vec2(
        py,
        &(0..n_pts)
            .map(|r| z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(z_arr)
}

#[pyfunction]
fn solve_system_incommensurate<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta_vec: Vec<f64>,
    num_modes: usize,
    z0: PyReadonlyArray1<'py, f64>,
    t_grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let t_sl = t_grid.as_slice()?;
    let d = z0_sl.len();
    let n_pts = t_sl.len();

    let mut solver = IncommensurateSOEFDESolver::new(beta_vec, num_modes);
    let z = solver.solve(&sys, z0_sl, t_sl);

    let z_arr = PyArray2::from_vec2(
        py,
        &(0..n_pts)
            .map(|r| z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(z_arr)
}

/// Pure-Rust MemoryErrorController exposed as a Python class for direct drop-in use.
#[pyclass(name = "RustMemoryController")]
struct PyMemoryController {
    inner: MemoryErrorController,
}

#[pymethods]
impl PyMemoryController {
    #[new]
    #[pyo3(signature = (beta, delta_t, t_horizon, tol=1e-4, k_init=12, k_min=4, k_max=48, delta_k=4, prune_ratio=0.05, patience=3, gl_order=4, estimator_mode="projected", grace_steps=3, expand_cooldown=6, prune_cooldown=8))]
    #[allow(clippy::too_many_arguments)]
    fn new(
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
        estimator_mode: &str,
        grace_steps: usize,
        expand_cooldown: usize,
        prune_cooldown: usize,
    ) -> Self {
        Self {
            inner: MemoryErrorController::new(
                beta,
                delta_t,
                t_horizon,
                tol,
                k_init,
                k_min,
                k_max,
                delta_k,
                prune_ratio,
                patience,
                gl_order,
            )
            .with_estimator(estimator_mode, grace_steps, expand_cooldown, prune_cooldown),
        }
    }

    #[getter]
    fn current_k(&self) -> usize {
        self.inner.current_k
    }

    #[getter]
    fn cooldown(&self) -> usize {
        self.inner.cooldown
    }

    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.current_soe.lambdas.clone().into_pyarray(py)
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.current_soe.weights.clone().into_pyarray(py)
    }

    #[pyo3(signature = (m_state, z_curr=None))]
    fn estimate_error(
        &self,
        m_state: PyReadonlyArray2<'_, f64>,
        z_curr: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<f64> {
        let m_sl = m_state.as_slice()?;
        let z_sl = match z_curr {
            Some(ref z) => Some(z.as_slice()?),
            None => None,
        };
        Ok(self.inner.estimate_error(m_sl, z_sl))
    }
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, dt, z0, n_steps, local_steps=8, tol=1e-6, level=1, base_intervals=8, include_ir_mode=true, track_cert=true))]
#[allow(clippy::too_many_arguments)]
fn solve_system_hybrid<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    dt: f64,
    z0: PyReadonlyArray1<'py, f64>,
    n_steps: usize,
    local_steps: usize,
    tol: f64,
    level: usize,
    base_intervals: usize,
    include_ir_mode: bool,
    track_cert: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let t_horizon = (n_steps as f64) * dt;
    let solver = HybridLocalDistantSolver::new(
        beta,
        dt,
        t_horizon,
        local_steps,
        tol,
        level,
        base_intervals,
        include_ir_mode,
    );
    let sol = solver.solve(&sys, z0_sl, n_steps, track_cert);
    let d = sol.d;
    let z_arr = PyArray2::from_vec2(
        py,
        &(0..=n_steps)
            .map(|r| sol.z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;
    let out = PyDict::new(py);
    out.set_item("z", z_arr)?;
    out.set_item("k_active", sol.k_active)?;
    out.set_item("local_steps", sol.local_steps)?;
    out.set_item("total_mode_updates", sol.total_mode_updates)?;
    out.set_item("eps_abs_kernel", sol.eps_abs_kernel)?;
    out.set_item("cert_error_bound", sol.cert_error_bound)?;
    out.set_item("working_mem_bytes", sol.working_mem_bytes)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, dt, z0, n_steps, local_steps=8, tol=1e-4, base_intervals=8, fallback_n_threshold=256, max_level=3))]
#[allow(clippy::too_many_arguments)]
fn solve_system_cost_aware_hybrid<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    dt: f64,
    z0: PyReadonlyArray1<'py, f64>,
    n_steps: usize,
    local_steps: usize,
    tol: f64,
    base_intervals: usize,
    fallback_n_threshold: usize,
    max_level: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let sol = rs_solve_cost_aware_hybrid(
        &sys,
        beta,
        dt,
        z0_sl,
        n_steps,
        local_steps,
        tol,
        base_intervals,
        fallback_n_threshold,
        max_level,
    );
    let d = sol.d;
    let z_arr = PyArray2::from_vec2(
        py,
        &(0..=n_steps)
            .map(|r| sol.z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;
    let out = PyDict::new(py);
    out.set_item("z", z_arr)?;
    out.set_item("used_fallback", sol.used_fallback)?;
    out.set_item("active_level", sol.active_level)?;
    out.set_item("k_active", sol.k_active)?;
    out.set_item("cert_error_bound", sol.cert_error_bound)?;
    out.set_item("eps_abs_kernel", sol.eps_abs_kernel)?;
    out.set_item("total_mode_updates", sol.total_mode_updates)?;
    out.set_item("num_level_switches", sol.num_level_switches)?;
    out.set_item("working_mem_bytes", sol.working_mem_bytes)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, dt, z0, n_steps, tol=1e-6, level=1, base_intervals=8))]
#[allow(clippy::too_many_arguments)]
fn solve_system_mclean_pure<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    dt: f64,
    z0: PyReadonlyArray1<'py, f64>,
    n_steps: usize,
    tol: f64,
    level: usize,
    base_intervals: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_sl = z0.as_slice()?;
    let (z, k_active) =
        rs_solve_mclean_pure_soe(&sys, beta, dt, z0_sl, n_steps, tol, level, base_intervals);
    let d = z0_sl.len();
    let z_arr = PyArray2::from_vec2(
        py,
        &(0..=n_steps)
            .map(|r| z[r * d..(r + 1) * d].to_vec())
            .collect::<Vec<_>>(),
    )?;
    let out = PyDict::new(py);
    out.set_item("z", z_arr)?;
    out.set_item("k_active", k_active)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, dt, z0_batch, n_steps, local_steps=8, tol=1e-6, level=1, base_intervals=8, include_ir_mode=true, num_threads=1))]
#[allow(clippy::too_many_arguments)]
fn solve_batch_hybrid<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    dt: f64,
    z0_batch: PyReadonlyArray2<'py, f64>,
    n_steps: usize,
    local_steps: usize,
    tol: f64,
    level: usize,
    base_intervals: usize,
    include_ir_mode: bool,
    num_threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let shape = z0_batch.shape();
    let batch_size = shape[0];
    let d = shape[1];
    let z0_sl = z0_batch.as_slice()?;
    let t_horizon = (n_steps as f64) * dt;
    let solver = HybridLocalDistantSolver::new(
        beta,
        dt,
        t_horizon,
        local_steps,
        tol,
        level,
        base_intervals,
        include_ir_mode,
    );
    let flat = match sys {
        BuiltinSystem::MittagLeffler(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
        BuiltinSystem::Duffing(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
        BuiltinSystem::VanDerPol(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
        BuiltinSystem::Lorenz(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
        BuiltinSystem::FitzHughNagumo(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
        BuiltinSystem::MultiscaleTransient(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
        BuiltinSystem::CoupledRing(s) => {
            solver.solve_batch(&s, z0_sl, batch_size, d, n_steps, num_threads)
        }
    };
    let traj_len = (n_steps + 1) * d;
    let arr = PyArray2::from_vec2(
        py,
        &(0..batch_size)
            .map(|b| flat[b * traj_len..(b + 1) * traj_len].to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok(arr)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, dt, z0, n_steps, local_steps=8, tol=1e-8, level=2, base_intervals=8, macro_m=16, theta_split=0.10))]
#[allow(clippy::too_many_arguments)]
fn solve_system_multirate<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    dt: f64,
    z0: PyReadonlyArray1<'py, f64>,
    n_steps: usize,
    local_steps: usize,
    tol: f64,
    level: usize,
    base_intervals: usize,
    macro_m: usize,
    theta_split: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let z0_vec = z0.as_slice()?.to_vec();
    let d = z0_vec.len();
    let t_horizon = (n_steps as f64) * dt;
    let solver = MultirateHybridSolver::new(
        beta,
        dt,
        t_horizon,
        local_steps,
        tol,
        level,
        base_intervals,
        macro_m,
        theta_split,
    );
    let sol = py.allow_threads(|| solver.solve(&sys, &z0_vec, n_steps));
    let z_arr = PyArray2::zeros(py, [n_steps + 1, d], false);
    unsafe {
        z_arr.as_slice_mut()?.copy_from_slice(&sol.z);
    }
    let out = PyDict::new(py);
    out.set_item("z", z_arr)?;
    out.set_item("k_total", sol.k_total)?;
    out.set_item("k_fast", sol.k_fast)?;
    out.set_item("k_slow", sol.k_slow)?;
    out.set_item("macro_m", sol.macro_m)?;
    out.set_item("mode_updates", sol.mode_updates)?;
    out.set_item("single_rate_equiv_updates", sol.single_rate_equiv_updates)?;
    out.set_item("working_mem_bytes", sol.working_mem_bytes)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (system_name, system_params, beta, dt, z0_batch, n_steps, local_steps=8, tol=1e-8, level=2, base_intervals=8, macro_m=16, theta_split=0.10, num_threads=1, store_full=true))]
#[allow(clippy::too_many_arguments)]
fn solve_batch_multirate_zerocopy<'py>(
    py: Python<'py>,
    system_name: &str,
    system_params: &Bound<'py, PyDict>,
    beta: f64,
    dt: f64,
    z0_batch: PyReadonlyArray2<'py, f64>,
    n_steps: usize,
    local_steps: usize,
    tol: f64,
    level: usize,
    base_intervals: usize,
    macro_m: usize,
    theta_split: f64,
    num_threads: usize,
    store_full: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sys = BuiltinSystem::from_name_and_params(system_name, system_params)?;
    let shape = z0_batch.shape();
    let batch_size = shape[0];
    let d = shape[1];
    let z0_slice = z0_batch.as_slice()?;
    let cols = if store_full { (n_steps + 1) * d } else { d };
    let out_arr = PyArray2::zeros(py, [batch_size, cols], false);
    let out_slice = unsafe { out_arr.as_slice_mut()? };
    let t_horizon = (n_steps as f64) * dt;
    let solver = MultirateHybridSolver::new(
        beta,
        dt,
        t_horizon,
        local_steps,
        tol,
        level,
        base_intervals,
        macro_m,
        theta_split,
    );
    // Run completely GIL-free writing directly into NumPy's pre-allocated contiguous buffer!
    py.allow_threads(|| {
        match sys {
            BuiltinSystem::MittagLeffler(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
            BuiltinSystem::Duffing(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
            BuiltinSystem::VanDerPol(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
            BuiltinSystem::Lorenz(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
            BuiltinSystem::FitzHughNagumo(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
            BuiltinSystem::MultiscaleTransient(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
            BuiltinSystem::CoupledRing(s) => solver.solve_batch_into(
                &s, z0_slice, batch_size, d, n_steps, num_threads, store_full, out_slice,
            ),
        }
    });
    Ok(out_arr)
}

#[pymodule]
fn _adamem_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gamma, m)?)?;
    m.add_function(wrap_pyfunction!(digamma, m)?)?;
    m.add_function(wrap_pyfunction!(mittag_leffler, m)?)?;
    m.add_function(wrap_pyfunction!(dyadic_generate, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_soe_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(compute_projection_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(apply_state_transition, m)?)?;
    m.add_function(wrap_pyfunction!(apply_adjoint_transition, m)?)?;
    m.add_function(wrap_pyfunction!(compute_etd_operators, m)?)?;
    m.add_function(wrap_pyfunction!(generate_graded_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(get_optimal_grading_exponent, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_adaptive, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_fixed, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_full_history, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_incommensurate, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_cost_aware_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_mclean_pure, m)?)?;
    m.add_function(wrap_pyfunction!(solve_batch_hybrid, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system_multirate, m)?)?;
    m.add_function(wrap_pyfunction!(solve_batch_multirate_zerocopy, m)?)?;
    m.add_class::<PyMemoryController>()?;
    Ok(())
}
