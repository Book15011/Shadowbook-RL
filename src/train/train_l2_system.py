"""Train L2 (SAC) on top of the scripted re-peg L3, with L1 neutral (docs/REVIEW_PLAN.md,
"Scripted re-peg L3 that follows L2, then L2 + L3 vs TWAP").

Why a separate entry point: src/train/train_l2.py is built around loading a frozen RL L3
checkpoint (RecurrentPPO + VecNormalize, refuses L3 v2 checkpoints). Here the L3 is the
scripted RepegExecutor (src/agents/scripted_l3.py) and every env setting comes from one env
config (src/envs/env_config.py), so the env/wrapper construction is different; the SAC setup
(hyperparameters, VecNormalize, gradient-steps rule, gamma) is reused from train_l2.py.

Data discipline: training days are the train split up to --train-end (default 2025-05-31);
checkpoints are scored on --eval-start..--eval-end (default 2025-06-01..2025-07-15, held-out
TRAIN days -- never val), against TWAP and the neutral L2 on the same paired seeds. Val is used
once, later, by the system benchmark.

L2 reward: l2_reward_mode="l3_passthrough" sums the env's per-tick reward over the window. The
system config sets the env reward to the dense mark-to-market IS with the `touch` completion
mark (R-014) and no shaping, so L2's reward is exactly the change in completion-aware IS over
its window and the episode sum telescopes to -kappa * IS - Phi(0).

Learning aids (opt-in, src/envs/l2_wrappers.py): --paired-reward (reward relative to a neutral
shadow run on the same episode, cancelling market noise), --residual-action H_M,H_U (small steps
around neutral; action 0 = neutral), --algo ppo (no pessimistic twin critic).

usage: PYTHONPATH=. python -m src.train.train_l2_system --env-config configs/system_v1.yaml \
           --run-name sys1 --total-timesteps 200000 [--fixed-checkpoint-ticks 300]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from src.data.split import load_split
from src.train.train_l2 import L2_GAMMA, _resolve_gradient_steps

EVAL_SEED_BASE = 8_000_000      # tune-day seeds (the same base the tune-day checks used)
# Benchmark B (and the tune-time comparison): the neutral L2 action. With the material-top-up
# rule, (1.0, 0.5) -> c = 150 ticks is the best scripted setting on tune days (-0.30 +- 0.09 bps vs
# TWAP; the fixed 300-tick cadence, u = 0.28, scored -0.25), so B is the natural neutral.
NEUTRAL = (1.0, 0.5)


def make_system_env(cfg: dict, date_range: tuple[str, str], horizon: int, lookback: int,
                    fixed_checkpoint_ticks: int | None, cache_days: int = 2):
    """Base env from the config + scripted re-peg L3 + FrozenL3Wrapper (L2's env)."""
    from src.agents.scripted_l3 import RepegExecutor
    from src.envs.env_config import build_env, window_ticks
    from src.envs.wrappers import FrozenL3Wrapper
    env = build_env(cfg, date_range=date_range, horizon_ticks=horizon, lookback_ticks=lookback)
    env._MAX_CACHED_DAYS = cache_days
    ex = RepegExecutor(env, fixed_checkpoint_ticks=fixed_checkpoint_ticks, window=window_ticks(cfg),
                       topup_wait_ticks=int(cfg.get("l3_topup_wait_ticks", 0)))   # T6: W20 = 200
    return FrozenL3Wrapper(env, ex, None, ticks_per_l2_decision=window_ticks(cfg), l2_include_prev_action=False,
                           l3_deterministic=True, l2_reward_mode="l3_passthrough",
                           target_end_of_window=bool(cfg.get("l2_target_end_of_window", False)))


def wrap_l2(fw, paired: bool, residual: tuple[float, float] | None):
    from src.envs.l2_wrappers import PairedNeutralReward, ResidualL2Action
    if paired:
        fw = PairedNeutralReward(fw)
    if residual:
        fw = ResidualL2Action(fw, *residual)
    return fw


def _worker(rank, cfg, date_range, horizon, lookback, fixed, seed, paired=False, residual=None):
    def _init():
        torch.set_num_threads(1)
        torch.manual_seed(seed + rank)
        return wrap_l2(make_system_env(cfg, date_range, horizon, lookback, fixed), paired, residual)
    return _init


class TuneEvalCallback(BaseCallback):
    """Every eval_freq steps: deterministic L2 on n held-out train-day episodes; IS vs TWAP and
    vs the neutral L2 on the same seeds (computed once). Keeps the best checkpoint by mean IS."""

    def __init__(self, cfg, date_range, horizon, lookback, fixed, eval_freq, n_episodes, best_prefix, verbose=1,
                 residual=None):
        super().__init__(verbose)
        self.residual = residual
        self.cfg, self.dr, self.h, self.lb, self.fixed = cfg, date_range, horizon, lookback, fixed
        self.eval_freq, self.n, self.best_prefix = eval_freq, n_episodes, best_prefix
        self.seeds = [EVAL_SEED_BASE + i for i in range(n_episodes)]
        self.history, self.best, self._last = [], np.inf, 0

    def _on_training_start(self):
        from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
        self.env = make_system_env(self.cfg, self.dr, self.h, self.lb, self.fixed, cache_days=1)
        base = self.env.unwrapped
        tw = []
        for s in self.seeds:
            base.l2_target_slice_ratio_override, base.l2_urgency = None, 0.5
            tw.append(run_episode(base, TWAPPolicy(n_slices=10), seed=s, horizon_ticks=self.h)["is_result"].is_total_bps)
        self.twap = np.array(tw)
        self.neutral = np.array([self._episode(lambda o: np.array(NEUTRAL, dtype=np.float32), s) for s in self.seeds])
        print(f"[TuneEval] {self.n} tune-day episodes: TWAP {self.twap.mean():.4f} bps, "
              f"neutral L2 + re-peg L3 {self.neutral.mean():.4f} (d {np.mean(self.neutral - self.twap):+.4f})", flush=True)

    def _episode(self, policy, seed):
        obs, _ = self.env.reset(seed=seed)
        while True:
            obs, _, term, trunc, info = self.env.step(policy(obs))
            if term or trunc:
                return float(info["implementation_shortfall"].is_total_bps)

    def _on_step(self):
        if self.num_timesteps - self._last < self.eval_freq:
            return True
        self._last = self.num_timesteps
        vn = self.model.get_vec_normalize_env()

        def pol(o):
            o = vn.normalize_obs(o[None, :]) if vn is not None else o[None, :]
            a = self.model.predict(o, deterministic=True)[0][0]
            if self.residual:
                from src.envs.l2_wrappers import map_residual
                a = map_residual(a, *self.residual)
            return a
        l2 = np.array([self._episode(pol, s) for s in self.seeds])
        rec = {"step": int(self.num_timesteps), "l2_is": float(l2.mean()),
               "d_vs_twap": float(np.mean(l2 - self.twap)), "d_vs_neutral": float(np.mean(l2 - self.neutral)),
               "se_vs_neutral": float(np.std(l2 - self.neutral, ddof=1) / np.sqrt(self.n))}
        self.history.append(rec)
        print(f"[TuneEval] step={rec['step']} L2 IS {rec['l2_is']:.4f} | vs TWAP {rec['d_vs_twap']:+.4f} | "
              f"vs neutral {rec['d_vs_neutral']:+.4f} +- {rec['se_vs_neutral']:.4f}", flush=True)
        self.logger.record("tune/l2_is_bps", rec["l2_is"])
        self.logger.record("tune/d_vs_neutral", rec["d_vs_neutral"])
        # every evaluated checkpoint is kept, so the top ones can be re-scored on fresh seeds
        self.model.save(f"{self.best_prefix}_eval_{rec['step']}")
        if vn is not None:
            vn.save(f"{self.best_prefix}_eval_{rec['step']}_vecnormalize.pkl")
        if rec["l2_is"] < self.best:
            self.best = rec["l2_is"]
            self.model.save(f"{self.best_prefix}_best")
            if vn is not None:
                vn.save(f"{self.best_prefix}_best_vecnormalize.pkl")
            print(f"[TuneEval] new best -> {self.best_prefix}_best.zip", flush=True)
        return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env-config", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--total-timesteps", type=int, required=True)
    p.add_argument("--fixed-checkpoint-ticks", type=int, default=None,
                   help="scripted L3 top-up cadence; default: set by L2's urgency, c(u)")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--gamma", type=float, default=L2_GAMMA)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-end", default="2025-05-31")
    p.add_argument("--eval-start", default="2025-06-01")
    p.add_argument("--eval-end", default="2025-07-15")
    p.add_argument("--eval-freq", type=int, default=40_000)
    p.add_argument("--n-eval-episodes", type=int, default=100)
    p.add_argument("--horizon-ticks", type=int, default=3000)
    p.add_argument("--lookback-ticks", type=int, default=10)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--algo", default="sac", choices=["sac", "ppo"])
    p.add_argument("--paired-reward", action="store_true")
    p.add_argument("--residual-action", default=None, help="H_M,H_U half-widths around neutral, e.g. 0.3,0.3")
    a = p.parse_args()
    residual = tuple(float(x) for x in a.residual_action.split(",")) if a.residual_action else None

    from src.envs.env_config import load_env_config, window_ticks
    cfg = load_env_config(a.env_config)
    if not cfg.get("env", {}).get("causal_obs_norm", False):
        raise SystemExit("the system config must set env.causal_obs_norm: true (R-019)")
    if int(cfg.get("l3_decision_ticks", 1)) != 1 or cfg.get("synthetic_l2", {}).get("enabled", False):
        raise SystemExit("l3_decision_ticks != 1 / synthetic_l2.enabled are not supported here (L2 is real, L3 scripted)")
    if a.fixed_checkpoint_ticks is not None and a.fixed_checkpoint_ticks % window_ticks(cfg):
        raise SystemExit(f"--fixed-checkpoint-ticks must be a multiple of the L2 window ({window_ticks(cfg)})")
    if a.device == "cpu":
        torch.set_num_threads(4)   # the SubprocVecEnv workers need the other cores (oversubscription)
    out = Path("models")
    final, final_vn = out / f"l2_system_{a.run_name}.zip", out / f"l2_system_{a.run_name}_vecnormalize.pkl"
    if final.exists() or (out / f"l2_system_{a.run_name}_best.zip").exists():
        raise SystemExit(f"run name {a.run_name!r} already used in models/ -- pick a new one")
    train_days = [d for d in load_split("train") if d.isoformat() <= a.train_end]
    train_dr = (train_days[0].isoformat(), train_days[-1].isoformat())
    if a.eval_start <= a.train_end:
        raise SystemExit("--eval-start must be after --train-end (held-out train days)")
    all_train = [d.isoformat() for d in load_split("train")]
    if not (all_train[0] <= a.eval_start and a.eval_end <= all_train[-1]):
        raise SystemExit(f"tune-eval days must lie inside the train split ({all_train[0]}..{all_train[-1]}); "
                         "val and test are never used here")
    print(f"=== L2 system training run_name={a.run_name} ===\n  config={a.env_config}\n  train days {train_dr} "
          f"({len(train_days)})\n  tune-eval days {a.eval_start}..{a.eval_end}\n  scripted L3: re-peg, "
          f"checkpoints {'fixed ' + str(a.fixed_checkpoint_ticks) if a.fixed_checkpoint_ticks else 'c(urgency)'} | algo={a.algo} paired_reward={a.paired_reward} residual_action={residual}\n"
          f"  args={vars(a)}", flush=True)

    vec = SubprocVecEnv([_worker(i, cfg, train_dr, a.horizon_ticks, a.lookback_ticks, a.fixed_checkpoint_ticks, a.seed,
                                 a.paired_reward, residual) for i in range(a.n_envs)])
    vec = VecNormalize(VecMonitor(vec), norm_obs=True, norm_reward=True, clip_obs=5.0, gamma=a.gamma)
    if a.algo == "sac":
        model = SAC("MlpPolicy", vec, buffer_size=500_000, gamma=a.gamma, batch_size=256, tau=0.005,
                    learning_rate=3e-4, train_freq=1, gradient_steps=_resolve_gradient_steps(a.n_envs, None),
                    tensorboard_log="logs/l2_system/", device=a.device, seed=a.seed, verbose=1)
    else:   # PPO: no pessimistic twin critic (tests the risk-aversion explanation)
        model = PPO("MlpPolicy", vec, n_steps=256, batch_size=256, learning_rate=3e-4, gamma=a.gamma,
                    gae_lambda=0.95, tensorboard_log="logs/l2_system/", device=a.device, seed=a.seed, verbose=1)
    ckpt_dir = out / "l2_system_checkpoints"
    cbs = [CheckpointCallback(save_freq=max(1, (a.total_timesteps // 8) // a.n_envs), save_path=str(ckpt_dir),
                              name_prefix=f"l2_system_{a.run_name}", save_vecnormalize=True),
           TuneEvalCallback(cfg, (a.eval_start, a.eval_end), a.horizon_ticks, a.lookback_ticks,
                            a.fixed_checkpoint_ticks, a.eval_freq, a.n_eval_episodes, str(out / f"l2_system_{a.run_name}"),
                            residual=residual)]
    model.learn(total_timesteps=a.total_timesteps, callback=CallbackList(cbs), progress_bar=False)
    model.save(str(final.with_suffix("")))
    vec.save(str(final_vn))
    shutil.copy(a.env_config, out / f"l2_system_{a.run_name}_env_config.yaml")
    json.dump({"args": vars(a), "tune_history": cbs[1].history, "train_days": train_dr},
              open(out / f"l2_system_{a.run_name}_meta.json", "w"), indent=1)
    print(f"Saved model to {final}, VecNormalize to {final_vn}", flush=True)


if __name__ == "__main__":
    main()
