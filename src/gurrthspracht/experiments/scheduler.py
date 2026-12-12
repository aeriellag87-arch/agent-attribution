"""Experiment planning, resource estimation and budgets (MacBook M2, 32 GB unified memory)."""
from __future__ import annotations

import hashlib
import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from gurrthspracht.agents.configuration import AgentConfig
from gurrthspracht.benchmark.generator import PromptSpec, association_scenes, build_prompt, recommendation_scenes, sensory_scenes, generate_challenges


@dataclass
class Budget:
    max_requests: int = 200
    max_generated_tokens: int = 400_000
    cloud_concurrency: int = 4            # OpenRouter / other paid gateways
    ollama_cloud_concurrency: int = 3     # Ollama Cloud returns 429 above a small concurrent-request limit
    local_concurrency: int = 1           # enforced: local inference is always sequential
    min_available_gb: float = 4.0
    max_retries: int = 3
    max_cost_usd: float = 5.0            # hard stop for paid gateways (OpenRouter)


@dataclass
class Trial:
    trial_id: str
    agent: AgentConfig
    spec: PromptSpec
    seed: int

    @property
    def is_cloud(self) -> bool:
        return self.agent.backend != "local"


@dataclass
class Plan:
    run_name: str
    stage: str
    db: str
    trials: list[Trial]
    budget: Budget
    raw: dict = field(default_factory=dict)


def _h(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def expand_agents(templates: list[dict]) -> list[AgentConfig]:
    out = []
    for t in templates:
        t = dict(t)
        vary = t.pop("vary", {}) or {}
        keys = list(vary)
        for combo in itertools.product(*[vary[k] for k in keys]) if keys else [()]:
            d = {**t, **dict(zip(keys, combo))}
            suffix = "".join(f"/{k}={v}" for k, v in zip(keys, combo))
            d["name"] = t["name"] + suffix
            out.append(AgentConfig(**d))
    return out


def load_plan(path: str | Path) -> Plan:
    raw = yaml.safe_load(Path(path).read_text())
    ch_cfg = raw.get("challenges", {})
    challenges = generate_challenges(n=ch_cfg.get("n", 20), seed=ch_cfg.get("seed", 2026),
                                     sizes=tuple(ch_cfg.get("sizes", (4, 6, 8, 12))))
    if ch_cfg.get("kind") == "associations":
        challenges = association_scenes()
    if ch_cfg.get("kind") == "recommend":
        challenges = recommendation_scenes()
    if ch_cfg.get("kind") == "sensory":
        challenges = sensory_scenes()
    if ch_cfg.get("limit"):
        challenges = challenges[:: max(1, len(challenges) // ch_cfg["limit"])][: ch_cfg["limit"]]
    if ch_cfg.get("only_sizes"):
        challenges = [c for c in challenges if c.size in ch_cfg["only_sizes"]]
    agents = expand_agents(raw["agents"])
    conditions = raw.get("conditions", ["english"])
    reps = raw.get("reps", 1)
    variants = raw.get("prompt_variants", [0])
    formats = raw.get("output_formats", ["json"])
    # optional explicit task list: [{output_format: to_gurr, conditions: [english]}, ...]
    combos = ([(cond, pv, t["output_format"]) for t in raw["tasks"] for cond in t["conditions"] for pv in variants]
              if raw.get("tasks") else list(itertools.product(conditions, variants, formats)))
    trials = []
    for ag in agents:
        for c, rep, (cond, pv, fmt) in itertools.product(challenges, range(reps), combos):
            spec = build_prompt(c, cond, rep, pv, output_format=fmt)
            seed = int(_h("seed", c.challenge_id, cond, rep, pv)[:8], 16)  # shared across agents (paired)
            tid = _h(ag.config_hash(), c.challenge_id, cond, rep, pv, spec.user_prompt)[:24]
            trials.append(Trial(tid, ag, spec, seed))
    return Plan(raw.get("run_name", Path(path).stem), raw.get("stage", "adhoc"),
                raw.get("db", f"experiments/{raw.get('run_name', Path(path).stem)}/trials.sqlite"),
                trials, Budget(**raw.get("budget", {})), raw)


# Rough throughput priors (tokens/s) used only for dry-run estimates; replaced by
# measured values from the store when available.
PRIOR_TPS = {"local": 25.0, "cloud_via_local": 80.0, "cloud_direct": 80.0, "openrouter": 80.0}
PRIOR_PROMPT_TPS = {"local": 400.0, "cloud_via_local": 2000.0, "cloud_direct": 2000.0, "openrouter": 2000.0}


def estimate(plan: Plan, done: set[str] | None = None, measured: dict[str, float] | None = None) -> dict:
    done = done or set()
    todo = [t for t in plan.trials if t.trial_id not in done]
    by_model: dict[str, dict] = defaultdict(lambda: {"requests": 0, "prompt_tokens": 0, "max_gen_tokens": 0,
                                                     "est_seconds": 0.0, "backend": ""})
    for t in todo:
        m = by_model[t.agent.model]
        ptoks = len(t.spec.user_prompt) / 3.5 + 60
        m["backend"] = t.agent.backend
        m["requests"] += 1
        m["prompt_tokens"] += int(ptoks)
        m["max_gen_tokens"] += t.agent.sampling.num_predict
        if measured and t.agent.model in measured:
            m["est_seconds"] += measured[t.agent.model]
        else:
            m["est_seconds"] += ptoks / PRIOR_PROMPT_TPS[t.agent.backend] + 150 / PRIOR_TPS[t.agent.backend]
    local_s = sum(v["est_seconds"] for v in by_model.values() if v["backend"] == "local")
    cloud_s = sum(v["est_seconds"] for v in by_model.values() if v["backend"] != "local") / max(1, plan.budget.cloud_concurrency)
    total_req = sum(v["requests"] for v in by_model.values())
    total_gen = sum(v["max_gen_tokens"] for v in by_model.values())
    return {
        "run_name": plan.run_name, "total_trials": len(plan.trials), "already_done": len(plan.trials) - len(todo),
        "to_run": total_req, "max_generated_tokens_upper_bound": total_gen,
        "est_wall_clock_minutes": round(max(local_s, cloud_s) / 60, 1),
        "within_request_budget": total_req <= plan.budget.max_requests,
        "within_token_budget": total_gen <= plan.budget.max_generated_tokens,
        "by_model": dict(by_model),
    }
