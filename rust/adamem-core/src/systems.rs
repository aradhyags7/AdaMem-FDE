//! Standardized benchmark dynamical systems for pure-Rust native execution.

/// Trait for right-hand side vector field f(z, t).
pub trait VectorField {
    fn eval(&self, z: &[f64], t: f64, out: &mut [f64]);
}

/// Linear fractional decay: {}^C D_t^\beta x = -\lambda x.
#[derive(Clone, Copy, Debug)]
pub struct MittagLefflerDecay {
    pub decay_rate: f64,
}

impl VectorField for MittagLefflerDecay {
    #[inline]
    fn eval(&self, z: &[f64], _t: f64, out: &mut [f64]) {
        for (o, &zi) in out.iter_mut().zip(z.iter()) {
            *o = -self.decay_rate * zi;
        }
    }
}

/// Nonlinear fractional Duffing oscillator.
#[derive(Clone, Copy, Debug)]
pub struct FractionalDuffing {
    pub alpha: f64,
    pub mu: f64,
    pub delta: f64,
    pub gamma: f64,
    pub omega: f64,
}

impl Default for FractionalDuffing {
    fn default() -> Self {
        Self {
            alpha: -1.0,
            mu: 1.0,
            delta: 0.2,
            gamma: 0.3,
            omega: 1.0,
        }
    }
}

impl VectorField for FractionalDuffing {
    #[inline]
    fn eval(&self, z: &[f64], t: f64, out: &mut [f64]) {
        let x1 = z[0];
        let x2 = z[1];
        out[0] = x2;
        out[1] = -self.delta * x2
            - self.alpha * x1
            - self.mu * (x1 * x1 * x1)
            + self.gamma * (self.omega * t).cos();
    }
}

/// Nonlinear fractional Van der Pol oscillator.
#[derive(Clone, Copy, Debug)]
pub struct FractionalVanDerPol {
    pub mu: f64,
}

impl VectorField for FractionalVanDerPol {
    #[inline]
    fn eval(&self, z: &[f64], _t: f64, out: &mut [f64]) {
        let x1 = z[0];
        let x2 = z[1];
        out[0] = x2;
        out[1] = self.mu * (1.0 - x1 * x1) * x2 - x1;
    }
}

/// Chaotic 3D Fractional Lorenz attractor.
#[derive(Clone, Copy, Debug)]
pub struct FractionalLorenz {
    pub sigma: f64,
    pub rho: f64,
    pub beta_l: f64,
}

impl Default for FractionalLorenz {
    fn default() -> Self {
        Self {
            sigma: 10.0,
            rho: 28.0,
            beta_l: 8.0 / 3.0,
        }
    }
}

impl VectorField for FractionalLorenz {
    #[inline]
    fn eval(&self, state: &[f64], _t: f64, out: &mut [f64]) {
        let x = state[0];
        let y = state[1];
        let z = state[2];
        out[0] = self.sigma * (y - x);
        out[1] = x * (self.rho - z) - y;
        out[2] = x * y - self.beta_l * z;
    }
}
