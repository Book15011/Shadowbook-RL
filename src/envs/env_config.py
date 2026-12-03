"""One env config for training, eval and the L2 wrapper (docs/REVIEW_PLAN.md, L3 v2).

A model must never be evaluated in a different env than it was trained in, so every env
switch (D1-D8) and reward weight lives in ONE YAML that train_l3.py copies next to each
checkpoint and every consumer builds its env from. Absent keys keep LOBExecutionEnv's and
RewardWeights' own defaults, i.e. the original behaviour.
"""
from __future__ import annotations

import re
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
    "maker_fee_bps", "taker_fee_bps", "mtm_completion_mark", "causal_obs_norm", "impact", "latency_ticks",
    "cross_fill",
}
_SYNTH_KEYS = {"enabled", "ticks_per_window", "neutral_episode_prob", "resample_prob"}


def load_env_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    unknown = set(cfg) - {"env", "reward", "synthetic_l2", "l2_target_end_of_window", "l3_decision_ticks",
                          "l3_topup_wait_ticks", "description"}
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
    w = cfg.get("l3_topup_wait_ticks", 0)
    if not isinstance(w, int) or isinstance(w, bool) or w < 0:
        raise ValueError(f"l3_topup_wait_ticks must be an int >= 0 in {path}, got {w!r}")
    _validate_types(cfg, path)
    return cfg


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_types(cfg: dict[str, Any], path: Any) -> None:
    """Fail at load time, not hours into a run. PyYAML reads e.g. `1e-2` as a STRING and a
    quoted "false" as truthy -- both would otherwise surface late or not at all."""
    errs = []
    for f in fields(RewardWeights):
        if f.name not in cfg.get("reward", {}):
            continue
        v, t = cfg["reward"][f.name], str(f.type)
        if "bool" in t and not isinstance(v, bool):
            errs.append(f"reward.{f.name} must be true/false, got {v!r}")
        elif "float" in t and not _is_num(v):
            errs.append(f"reward.{f.name} must be a number, got {v!r} (write 0.01, not 1e-2)")
    env = cfg.get("env", {})
    for k in ("use_numeric_format", "force_complete_at_horizon", "tape_flow_features", "causal_obs_norm"):
        if k in env and not isinstance(env[k], bool):
            errs.append(f"env.{k} must be true/false, got {env[k]!r}")
    if "target_ceiling_band" in env and env["target_ceiling_band"] is not None and not (
            _is_num(env["target_ceiling_band"]) and env["target_ceiling_band"] >= 0):
        errs.append(f"env.target_ceiling_band must be a number >= 0 or null, got {env['target_ceiling_band']!r}")
    for k in ("fee_bps_per_fill", "maker_fee_bps", "taker_fee_bps"):
        if k in env and not (_is_num(env[k]) and env[k] >= 0):
            errs.append(f"env.{k} must be a number >= 0, got {env[k]!r}")
    if ("maker_fee_bps" in env) != ("taker_fee_bps" in env):
        errs.append("env.maker_fee_bps and env.taker_fee_bps must be set together")
    if "maker_fee_bps" in env and "fee_bps_per_fill" in env:
        errs.append("env.fee_bps_per_fill is unused when maker/taker fees are set -- remove it")
    if "mtm_completion_mark" in env:
        if env["mtm_completion_mark"] not in ("none", "touch", "liquidation"):
            errs.append(f"env.mtm_completion_mark must be none/touch/liquidation, got {env['mtm_completion_mark']!r}")
        elif env["mtm_completion_mark"] != "none" and cfg.get("reward", {}).get("dense_mtm_is") is not True:
            errs.append("env.mtm_completion_mark needs reward.dense_mtm_is: true (it changes the dense potential only)")
        elif env["mtm_completion_mark"] != "none" and env.get("force_complete_at_horizon") is not True:
            errs.append("env.mtm_completion_mark needs env.force_complete_at_horizon: true (else the sum does not telescope)")
    if "latency_ticks" in env:
        lt = env["latency_ticks"]
        if isinstance(lt, bool) or not isinstance(lt, int) or lt < 0:
            errs.append(f"env.latency_ticks must be an int >= 0, got {lt!r}")
        elif lt > 0 and cfg.get("reward", {}).get("subtract_twap_baseline"):
            errs.append("env.latency_ticks cannot be combined with reward.subtract_twap_baseline")
    if "cross_fill" in env:
        cf = env["cross_fill"]
        if cf not in ("off", "depth", "full"):
            errs.append(f"env.cross_fill must be 'off', 'depth' or 'full', got {cf!r}")
        elif cf != "off" and not env.get("trade_tape_dir"):
            errs.append("env.cross_fill needs env.trade_tape_dir")
    if env.get("impact"):
        from src.envs.market_impact import parse_impact
        try:
            parse_impact(env["impact"])
        except ValueError as e:
            errs.append(f"env.{e}")
        if not env.get("trade_tape_dir"):
            errs.append("env.impact needs env.trade_tape_dir")
        if cfg.get("reward", {}).get("subtract_twap_baseline"):
            errs.append("env.impact cannot be combined with reward.subtract_twap_baseline")
    if "schedule_window_ticks" in env and not (isinstance(env["schedule_window_ticks"], int)
                                                and env["schedule_window_ticks"] > 0):
        errs.append(f"env.schedule_window_ticks must be a positive int, got {env['schedule_window_ticks']!r}")
    if "offset_grid_bps" in env:
        g = env["offset_grid_bps"]
        if not (isinstance(g, list) and len(g) == 11 and all(_is_num(x) for x in g)
                and all(a < b for a, b in zip(g, g[1:])) and g[5] == 0
                and all(x < 0 for x in g[:5]) and all(x > 0 for x in g[6:])):
            errs.append("env.offset_grid_bps must be 11 strictly increasing numbers: 5 negative, 0 at index 5, 5 positive")
    syn = cfg.get("synthetic_l2", {})
    if "enabled" in syn and not isinstance(syn["enabled"], bool):
        errs.append(f"synthetic_l2.enabled must be true/false, got {syn['enabled']!r}")
    for k in ("neutral_episode_prob", "resample_prob"):
        if k in syn and not (_is_num(syn[k]) and 0.0 <= syn[k] <= 1.0):
            errs.append(f"synthetic_l2.{k} must be a number in [0, 1], got {syn[k]!r}")
    if "l2_target_end_of_window" in cfg and not isinstance(cfg["l2_target_end_of_window"], bool):
        errs.append("l2_target_end_of_window must be true/false")
    if "l3_decision_ticks" in cfg:
        k = cfg["l3_decision_ticks"]
        if not (isinstance(k, int) and not isinstance(k, bool) and k >= 1):
            errs.append(f"l3_decision_ticks must be a positive int, got {k!r}")
        elif window_ticks(cfg) % k:
            errs.append(f"l3_decision_ticks ({k}) must divide the L2 window ({window_ticks(cfg)} ticks)")
    if window_ticks(cfg) != env.get("schedule_window_ticks", window_ticks(cfg)):
        errs.append("synthetic_l2.ticks_per_window and env.schedule_window_ticks must match")
    if errs:
        raise ValueError(f"invalid env config {path}:\n  " + "\n  ".join(errs))


def window_ticks(cfg: dict[str, Any]) -> int:
    """The L2 decision window, one value for training, eval and serving."""
    return int(cfg.get("synthetic_l2", {}).get("ticks_per_window", cfg.get("env", {}).get("schedule_window_ticks", 50)))


_PERIODIC = re.compile(r"^(?P<prefix>.+)_(?P<n>\d+)_steps\.zip$")


def env_config_for_checkpoint(checkpoint: str | Path) -> Path:
    """Where train_l3.py saved the env config a checkpoint was trained with:
    periodic  models/l3_checkpoints/l3_ppo_<run>_<N>_steps.zip -> l3_ppo_<run>_env_config.yaml
    final     models/<stem>.zip                                -> <stem>_env_config.yaml"""
    p = Path(checkpoint)
    m = _PERIODIC.match(p.name)
    if m:
        return p.with_name(f"{m['prefix']}_env_config.yaml")
    return p.with_name(p.name.removesuffix(".zip") + "_env_config.yaml")


def check_vecnormalize_pairing(checkpoint: str | Path, vecnormalize: str | Path) -> None:
    """Periodic checkpoints and their VecNormalize stats are saved as matching pairs
    (..._<N>_steps.zip / ..._vecnormalize_<N>_steps.pkl); refuse a mismatched step count."""
    m = _PERIODIC.match(Path(checkpoint).name)
    mv = re.match(r"^(?P<prefix>.+)_vecnormalize_(?P<n>\d+)_steps\.pkl$", Path(vecnormalize).name)
    if m and mv and (m["n"] != mv["n"] or m["prefix"] != mv["prefix"]):
        raise ValueError(f"checkpoint {checkpoint} and VecNormalize {vecnormalize} are not a saved pair")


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


def decision_ticks(cfg: dict[str, Any]) -> int:
    """D9: L3 acts every this many ticks (1 = every tick, the original)."""
    return int(cfg.get("l3_decision_ticks", 1))


def wrap_decision_interval(env, cfg: dict[str, Any]):
    """D9: apply after wrap_synthetic_l2 (it must keep seeing single ticks)."""
    k = decision_ticks(cfg)
    if k == 1:
        return env
    from src.envs.decision_interval import DecisionInterval
    return DecisionInterval(env, k)


def wrap_synthetic_l2(env, cfg: dict[str, Any]):
    syn = cfg.get("synthetic_l2", {})
    if not syn.get("enabled", False):
        return env
    from src.envs.synthetic_l2 import SyntheticL2
    kw = {k: v for k, v in syn.items() if k not in ("enabled", "ticks_per_window")}
    return SyntheticL2(env, ticks_per_window=window_ticks(cfg),
                       target_end_of_window=bool(cfg.get("l2_target_end_of_window", False)), **kw)
