"""Van Genuchten-Mualem soil with trainable parameters, for estimating the soil together with the water table.

FitSoilVG: SoilVG whose theta_s, theta_r, alpha, n and Ks (any subset) are trained, each kept inside bounds through a
sigmoid (alpha and Ks on a log scale). The scaling of the equations (L, T, theta*, Ks, ss~) stays at the START values
(the reference), as in LayeredSoilVG and VarKsSoil, so the PDE residual keeps its form:
    storage M = (theta(h) - theta_r,ref) / theta*_ref + ss~ h~,   K~ = K(h) / Ks_ref.
With no parameter changed it equals SoilVG exactly. The air-entry option is not supported here.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from .soil import SoilVG

NAMES = ('theta_s', 'theta_r', 'alpha', 'n', 'Ks')
LOG_SCALE = ('alpha', 'Ks')
DEFAULT_BOUNDS = {'theta_s': (0.2, 0.6), 'theta_r': (0.0, 0.2), 'alpha': (0.1, 30.0), 'n': (1.05, 6.0),
                  'Ks': (1.0e-8, 1.0e-3)}


class FitSoilVG(SoilVG):
    def __init__(self, theta_s, theta_r, alpha, n, Ks, L, fit, bounds=None, device=None, **kwargs):
        super().__init__(theta_s=theta_s, theta_r=theta_r, alpha=alpha, n=n, Ks=Ks, L=L, **kwargs)
        if self.air_entry:
            raise ValueError('FitSoilVG does not support the air-entry option')
        self.start = {'theta_s': float(theta_s), 'theta_r': float(theta_r), 'alpha': float(alpha), 'n': float(n),
                      'Ks': float(Ks)}
        unknown = [k for k in fit if k not in NAMES]
        if unknown:
            raise ValueError(f'unknown soil parameters {unknown}')
        self.fit = [k for k in NAMES if k in fit]
        self.bounds = {k: tuple(float(x) for x in v) for k, v in {**DEFAULT_BOUNDS, **(bounds or {})}.items()}
        raw = {}
        for k in self.fit:
            lo, hi, v = self._scaled(k, self.start[k])
            u = (v - lo) / (hi - lo)
            if not 0.0 < u < 1.0:
                raise ValueError(f'start {k} = {self.start[k]} outside its bounds {self.bounds[k]}')
            raw[k] = nn.Parameter(torch.tensor(math.log(u / (1.0 - u)), dtype=torch.float64, device=device))
        self.raw = nn.ParameterDict(raw)

    def _scaled(self, k, v):
        lo, hi = self.bounds[k]
        if k in LOG_SCALE:
            return math.log(lo), math.log(hi), math.log(v)
        return lo, hi, v

    def parameters(self):
        return list(self.raw.parameters())

    def value(self, k):
        """Current value of parameter k (a scalar tensor if trained, else the start value)."""
        if k not in self.raw:
            return self.start[k]
        lo, hi, _ = self._scaled(k, self.start[k])
        v = lo + (hi - lo) * torch.sigmoid(self.raw[k])
        return torch.exp(v) if k in LOG_SCALE else v

    def current(self):
        return {k: float(self.value(k)) for k in NAMES}

    def _p(self):
        ts, tr, a, n, ks = (self.value(k) for k in NAMES)
        return ts, tr, a * self.L, n, 1.0 - 1.0 / n, ks / self.Ks

    def _se_vg(self, h, a_t, n, m):
        return (1.0 + (a_t * self._sabs(h)) ** n) ** (-m)

    def Se(self, h):
        _, _, a_t, n, m, _ = self._p()
        b = self._blend(h)
        return b + (1.0 - b) * self._se_vg(h, a_t, n, m)

    def theta(self, h):
        ts, tr, _, _, _, _ = self._p()
        return tr + (ts - tr) * self.Se(h)

    def K(self, h):
        _, _, a_t, n, m, kf = self._p()
        b = self._blend(h)
        se = self._se_vg(h, a_t, n, m)
        x = 1.0 - se ** (1.0 / m)
        x = torch.clamp(x, min=1e-30) if isinstance(x, torch.Tensor) else np.maximum(x, 1e-30)
        return kf * (b + (1.0 - b) * se ** self.l * (1.0 - x ** m) ** 2)

    def storage(self, h):
        return (self.theta(h) - self.theta_r) / self.theta_star + self.ss_t * h

    def log_prior(self, sd):
        """Sum of 0.5 ((log v - log v_start) / sd_k)^2 over the trained parameters with an sd (dict name -> sd)."""
        out = 0.0
        for k, s in (sd or {}).items():
            if k in self.raw:
                out = out + 0.5 * ((torch.log(self.value(k)) - math.log(self.start[k])) / float(s)) ** 2
        return out
