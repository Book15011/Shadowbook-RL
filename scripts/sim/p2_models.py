"""Pillar 2 model predictions (sign-aligned, bps). ONE definition, used at F2 (fits and conformal residuals on FIT)
and at A4 (V1 scoring). Every prediction uses only the flow, the frozen causal sigma_D / V_D and, for E3, the state
at the unit's start; no model sees the realised move (prereg §1, no double counting).

Inputs per unit (arrays): Q = |flow| (BTC), sig = causal sigma_D (fraction), V = causal V_D (BTC),
z = E3 state inputs (impact_state.state_z), t_s = horizon in seconds after the flow for events (P2-B), or the
bucket length for P2-A (flow spread over the bucket), sb = size-bucket index (for NE).
Models:
  E0           0
  E2           y sig sqrt(Q/V)                       y = 1.396 (T20, FIT-a), the same at every horizon
  E2x0.5/x1.5  amplitude brackets
  E3           y_sim m(z) sig sqrt(Q/V) lev          y_sim = y_e3 / transient_level_factor(5 min) (IA §6.1);
               lev = transient_level_factor(B) for a P2-A bucket of B seconds (flow spread evenly), and
               (1 - phi) + phi 0.5^(t/half_life) for a P2-B event t seconds after it (phi = 0.14, half-life 60 s)
  SQ-pub       0.9 sig sqrt(Q/V)                     (F1, Donier & Bonart 2015)
  SQ-cal       Y sig sqrt(Q/V)                       Y fitted at F2 per study x horizon x target
  SQ-cal-d     Y sig (Q/V)^d                         Y, d fitted at F2 (secondary)
  AL-pub       gamma sig (Q/V) (Theta/V)^(1/4)       gamma = 0.314, Theta = 2.1e7 BTC (F1, Almgren et al. 2005)
  AL-cal       gamma_cal sig (Q/V) (Theta/V)^(1/4)   fitted at F2 (published exponents)
  AL-cal-a     gamma sig (Q/V)^a (Theta/V)^(1/4)     gamma, a fitted at F2 (secondary)
  NE           mean aligned FIT-a response of the unit's size bucket (per study x horizon x target)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.envs import impact_state as IS  # noqa: E402

THETA = 2.1e7
MODELS = ("E0", "E2", "E2x0.5", "E2x1.5", "E3", "SQ-pub", "SQ-cal", "SQ-cal-d", "AL-pub", "AL-cal", "AL-cal-a", "NE")


def base(Q, sig, V, d=0.5):
    return sig * np.power(np.maximum(Q, 0.0) / V, d) * 1e4


def al_base(Q, sig, V, a=1.0):
    return sig * np.power(np.maximum(Q, 0.0) / V, a) * np.power(THETA / V, 0.25) * 1e4


def e3_level(study, t_s, phi, hl):
    if study == "A":
        return IS.transient_level_factor(phi, hl, bucket_s=float(t_s), n=int(round(t_s * 10)))
    return (1.0 - phi) + phi * 0.5 ** (np.asarray(t_s, dtype=float) / hl)


def predict(model, P, study, cell, Q, sig, V, z=None, t_s=None, sb=None):
    """P = frozen parameters (f2_frozen.json 'params'); cell = the fitted entry for this study x horizon x target."""
    if model == "E0":
        return np.zeros(len(Q))
    if model in ("E2", "E2x0.5", "E2x1.5"):
        f = {"E2": 1.0, "E2x0.5": 0.5, "E2x1.5": 1.5}[model]
        return f * P["E2"]["y"] * base(Q, sig, V)
    if model == "E3":
        e = P["E3"]
        m = IS.multiplier(z, e["coef"], e["norm"], e["lo"], e["hi"])
        return e["y_sim"] * m * base(Q, sig, V) * e3_level(study, t_s, e["phi"], e["half_life_s"])
    if model == "SQ-pub":
        return P["SQ-pub"]["Y"] * base(Q, sig, V)
    if model == "SQ-cal":
        return cell["SQ-cal"]["Y"] * base(Q, sig, V)
    if model == "SQ-cal-d":
        return cell["SQ-cal-d"]["Y"] * base(Q, sig, V, cell["SQ-cal-d"]["d"])
    if model == "AL-pub":
        return P["AL-pub"]["gamma"] * al_base(Q, sig, V)
    if model == "AL-cal":
        return cell["AL-cal"]["gamma"] * al_base(Q, sig, V)
    if model == "AL-cal-a":
        return cell["AL-cal-a"]["gamma"] * al_base(Q, sig, V, cell["AL-cal-a"]["a"])
    if model == "NE":
        return np.asarray(cell["NE"]["mean_by_size"], dtype=float)[sb]
    raise KeyError(model)


__all__ = ["MODELS", "predict", "base", "al_base", "e3_level", "THETA"]
