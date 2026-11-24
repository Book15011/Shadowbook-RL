"""One env config for training, eval and the L2 wrapper (docs/REVIEW_PLAN.md, L3 v2).

A model must never be evaluated in a different env than it was trained in, so every env
switch (D1-D8) and reward weight lives in ONE YAML that train_l3.py copies next to each
checkpoint and every consumer builds its env from. Absent keys keep LOBExecutionEnv's and
RewardWeights' own defaults, i.e. the original behaviour.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from src.envs.lob_execution_env import LOBExecutionEnv
from src.envs.reward import RewardWeights

_ENV_KEYS = {
    "data_dir", "use_numeric_format", "trade_tape_dir", "offset_mode", "offset_grid_bps",
    "force_complete_at_horizon", "target_ceiling_band", "schedule_window_ticks",
    "tape_flow_features", "fee_bps_per_fill", "min_size_mult", "max_size_mult",
}
_SYNTH_KEYS = {"enabled", "ticks_per_window", "neutral_episode_prob", "resample_prob"}


def load_env_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    unknown = set(cfg) - {"env", "reward", "synthetic_l2", "l2_target_end_of_window", "description"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    bad_env = set(cfg.get("env", {})) - _ENV_KEYS
    if bad_env:
        raise ValueError(f"unknown env keys in {path}: {sorted(bad_env)}")
    reward_fields = {f.name for f in fields(RewardWeights)}
    bad_rw = set(cfg.get("reward", {})) - reward_fields
    if bad_rw:
        raise ValueError(f"unknown reward keys in {path}: {sorted(bad_rw)}")
    bad_syn = set(cfg.get("synthetic_l2", {})) - _SYNTH_KEYS
    if bad_syn:
        raise ValueError(f"unknown synthetic_l2 keys in {path}: {sorted(bad_syn)}")
    return cfg


def reward_weights_from(cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> RewardWeights | None:
    kw = dict(cfg.get("reward", {}))
    kw.update(overrides or {})
    return RewardWeights(**kw) if kw else None


def build_env(
    cfg: dict[str, Any], *, date_range: tuple[str, str], horizon_ticks: int, lookback_ticks: int,
    reward_weights: RewardWeights | None = None, **extra: Any,
) -> LOBExecutionEnv:
    kw = dict(cfg.get("env", {}))
    if "offset_grid_bps" in kw:
        kw["offset_grid_bps"] = tuple(kw["offset_grid_bps"])
    kw.update(extra)
    return LOBExecutionEnv(
        date_range=date_range, horizon_ticks=horizon_ticks, lookback_ticks=lookback_ticks,
        reward_weights=reward_weights if reward_weights is not None else reward_weights_from(cfg), **kw,
    )


def wrap_synthetic_l2(env, cfg: dict[str, Any]):
    syn = cfg.get("synthetic_l2", {})
    if not syn.get("enabled", False):
        return env
    from src.envs.synthetic_l2 import SyntheticL2
    kw = {k: v for k, v in syn.items() if k != "enabled"}
    return SyntheticL2(env, target_end_of_window=bool(cfg.get("l2_target_end_of_window", False)), **kw)
