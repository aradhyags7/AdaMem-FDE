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

/// Fractional FitzHugh-Nagumo excitable neuron model.
#[derive(Clone, Copy, Debug)]
pub struct FractionalFitzHughNagumo {
    pub a: f64,
    pub b: f64,
    pub tau: f64,
    pub i_ext: f64,
}

impl Default for FractionalFitzHughNagumo {
    fn default() -> Self {
        Self {
            a: 0.7,
            b: 0.8,
            tau: 12.5,
            i_ext: 0.5,
        }
    }
}

impl VectorField for FractionalFitzHughNagumo {
    #[inline]
    fn eval(&self, state: &[f64], _t: f64, out: &mut [f64]) {
        let v = state[0];
        let w = state[1];
        out[0] = v - (v * v * v) / 3.0 - w + self.i_ext;
        out[1] = (v + self.a - self.b * w) / self.tau;
    }
}

/// Multiscale transient system with slow baseline and localized high-frequency wave packet.
#[derive(Clone, Copy, Debug)]
pub struct MultiscaleTransient {
    pub decay_rate: f64,
    pub burst_amp: f64,
    pub burst_center: f64,
    pub burst_width: f64,
    pub burst_freq: f64,
}

impl Default for MultiscaleTransient {
    fn default() -> Self {
        Self {
            decay_rate: 0.5,
            burst_amp: 4.0,
            burst_center: 2.5,
            burst_width: 0.35,
            burst_freq: 18.0,
        }
    }
}

impl VectorField for MultiscaleTransient {
    #[inline]
    fn eval(&self, state: &[f64], t: f64, out: &mut [f64]) {
        let dt_c = t - self.burst_center;
        let arg = -(dt_c * dt_c) / (2.0 * self.burst_width * self.burst_width);
        let burst = self.burst_amp * arg.exp() * (self.burst_freq * dt_c).cos();
        for (o, &zi) in out.iter_mut().zip(state.iter()) {
            *o = -self.decay_rate * zi + burst;
        }
    }
}

/// Arbitrary-dimensional coupled nonlinear oscillator ring for Phase XII-K scaling tests.
#[derive(Clone, Copy, Debug)]
pub struct CoupledOscillatorRing {
    pub damping: f64,
    pub coupling: f64,
    pub nonlin: f64,
}

impl Default for CoupledOscillatorRing {
    fn default() -> Self {
        Self {
            damping: 0.6,
            coupling: 0.25,
            nonlin: 0.8,
        }
    }
}

impl VectorField for CoupledOscillatorRing {
    #[inline]
    fn eval(&self, state: &[f64], t: f64, out: &mut [f64]) {
        let d = state.len();
        let drive = 0.2 * (1.2 * t).cos();
        for i in 0..d {
            let left = state[if i == 0 { d - 1 } else { i - 1 }];
            let right = state[if i + 1 == d { 0 } else { i + 1 }];
            let xi = state[i];
            out[i] = -self.damping * xi
                + self.coupling * (left - 2.0 * xi + right)
                - self.nonlin * xi.sin()
                + drive * ((i as f64) * 0.5).cos();
        }
    }
}
