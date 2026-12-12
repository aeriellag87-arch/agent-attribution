"""Resource-aware experiment runner.

* Local inference: strictly sequential, grouped by model, previous model unloaded
  (keep_alive=0) before switching families; waits while available memory is low.
* Cloud inference: bounded thread pool (``budget.cloud_concurrency``), runs alongside
  the local queue.
* Retries happen ONLY for transport/server errors (no response). Invalid or
  malformed model output is recorded as-is and never regenerated.
* Request and generated-token budgets are hard stops; Ctrl-C stops gracefully.
"""
from __future__ import annotations

import signal
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from gurrthspracht.agents.graph import run_trial
from gurrthspracht.env import redact
from gurrthspracht.experiments.checkpoint import Store, dumps
from gurrthspracht.experiments.scheduler import Plan, Trial
from gurrthspracht.inference.base import DEFAULT_LOCAL_HOST
from gurrthspracht.telemetry.memory import snapshot

TRANSIENT = ("429", "500", "502", "503", "504", "Connect", "Timeout", "RemoteProtocol", "ReadError")


class Runner:
    def __init__(self, plan: Plan, verbose: bool = True, retriever_factory=None):
        self.plan = plan
        self.store = Store(plan.db)
        self.verbose = verbose
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.n_requests = 0
        self.gen_tokens = 0
        self.cost_usd = 0.0
        self.n_done = 0
        self.retriever_factory = retriever_factory
        self._retrievers: dict = {}

    # -- budget -----------------------------------------------------------
    def _budget_ok(self) -> bool:
        b = self.plan.budget
        if self.n_requests >= b.max_requests:
            self.store.event(self.plan.run_name, "budget_stop", f"requests={self.n_requests}")
            return False
        if self.cost_usd >= b.max_cost_usd:
            self.store.event(self.plan.run_name, "budget_stop", f"cost_usd={self.cost_usd:.4f}")
            return False
        if self.gen_tokens >= b.max_generated_tokens:
            self.store.event(self.plan.run_name, "budget_stop", f"gen_tokens={self.gen_tokens}")
            return False
        return True

    def _wait_memory(self):
        need = self.plan.budget.min_available_gb * 1e9
        while not self.stop.is_set():
            s = snapshot()
            if s.available_bytes >= need and s.pressure_level != "critical":
                return
            self.store.event(self.plan.run_name, "memory_wait",
                             f"available={s.available_bytes / 1e9:.1f}GB pressure={s.pressure_level}")
            time.sleep(10)

    def _retriever(self, cfg):
        if cfg.retrieval == "none" or self.retriever_factory is None:
            return None
        key = (cfg.memory_namespace, cfg.memory_state, cfg.vector_store, cfg.embedding_model)
        if key not in self._retrievers:
            self._retrievers[key] = self.retriever_factory(cfg)
        return self._retrievers[key]

    # -- one trial ----------------------------------------------------------
    def _execute(self, t: Trial) -> None:
        with self.lock:
            if self.stop.is_set() or not self._budget_ok():
                self.stop.set()
                return
            self.n_requests += 1
        local = not t.is_cloud
        mem_before = snapshot().to_dict() if local else None
        state = None
        attempts = 0
        for attempt in range(self.plan.budget.max_retries + 1):
            attempts = attempt + 1
            state = run_trial(t.agent, t.spec, t.seed, retriever=self._retriever(t.agent))
            res = state["result"]
            if res["ok"] or not any(k in (res["error"] or "") for k in TRANSIENT):
                break
            time.sleep(min(90, 2 ** attempt * 5))
        res = state["result"]
        mem_after = snapshot().to_dict() if local else None
        if not local:
            res["server"]["cloud_memory"] = "unavailable"
        res["attempts"] = attempts
        gen = (res["server"] or {}).get("eval_count") or 0
        row = dict(
            trial_id=t.trial_id, run_name=self.plan.run_name, stage=self.plan.stage, agent_name=t.agent.name,
            config_hash=t.agent.config_hash(), config_json=t.agent.model_dump_json(), model=t.agent.model,
            backend=res["backend"], challenge_id=t.spec.challenge_id, condition=t.spec.condition, rep=t.spec.rep,
            prompt_variant=t.spec.prompt_variant, seed=t.seed, spec_json=dumps(t.spec.to_dict()),
            messages_json=dumps(state["messages"]), raw_text=state["raw_text"],
            observed_text=state["observed_text"], thinking_chars=len(res.get("thinking_text") or ""),
            result_json=redact(dumps({k: v for k, v in res.items() if k != "raw_text"})),
            validation_json=dumps(state["validation"]), features_json=dumps(state["features"]),
            retrieved_json=dumps(state.get("retrieved", [])), context_order_json=dumps(state.get("context_order", [])),
            timings_json=dumps(state.get("timings", {})), mem_before_json=dumps(mem_before),
            mem_after_json=dumps(mem_after), ok=int(res["ok"]), error=redact(res["error"] or "") or None,
        )
        with self.lock:
            self.store.put(row)
            self.gen_tokens += gen
            self.cost_usd += float((res["server"] or {}).get("cost_usd") or 0)
            self.n_done += 1
            if self.verbose:
                v = state["validation"]
                print(f"[{self.n_done}/{self._total}] {t.agent.name[:38]:38s} {t.spec.condition[:6]:6s} "
                      f"{t.spec.challenge_id} ok={res['ok']} valid={v['keys_exact']} acc={v['semantic_accuracy']:.2f} "
                      f"{(res.get('request_duration_s') or 0):.1f}s order={'|'.join(v['key_order'])[:60]}",
                      flush=True)

    @staticmethod
    def _unload(model: str):
        try:
            httpx.post(f"{DEFAULT_LOCAL_HOST}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
        except Exception:
            pass

    # -- run ---------------------------------------------------------------
    def run(self) -> dict:
        done = self.store.done_ids()
        todo = [t for t in self.plan.trials if t.trial_id not in done]
        self._total = len(todo)
        self.store.event(self.plan.run_name, "start", f"todo={len(todo)} skipped_done={len(self.plan.trials) - len(todo)}")
        old = signal.getsignal(signal.SIGINT)

        def _sigint(*_):
            print("\nInterrupt: finishing in-flight requests then stopping...", flush=True)
            self.stop.set()
        signal.signal(signal.SIGINT, _sigint)

        local_by_model: dict[str, list[Trial]] = defaultdict(list)
        cloud = []
        for t in todo:
            (cloud if t.is_cloud else local_by_model[t.agent.model]).append(t)

        # separate pools: Ollama Cloud has a low concurrent-request limit (HTTP 429)
        oc = [t for t in cloud if t.agent.backend in ("cloud_via_local", "cloud_direct")]
        orr = [t for t in cloud if t.agent.backend not in ("cloud_via_local", "cloud_direct")]
        pool = ThreadPoolExecutor(max_workers=max(1, self.plan.budget.cloud_concurrency))
        pool_oc = ThreadPoolExecutor(max_workers=max(1, self.plan.budget.ollama_cloud_concurrency))
        futs = [pool.submit(self._guarded, t) for t in orr] + [pool_oc.submit(self._guarded, t) for t in oc]
        prev = None
        for model, trials in local_by_model.items():
            if self.stop.is_set():
                break
            if prev is not None:
                self._unload(prev)
                self.store.event(self.plan.run_name, "unload", prev)
            self.store.event(self.plan.run_name, "load", model)
            for t in trials:
                if self.stop.is_set():
                    break
                self._wait_memory()
                self._guarded(t)
            prev = model
        for _ in as_completed(futs):
            pass
        pool.shutdown(wait=True)
        pool_oc.shutdown(wait=True)
        if prev is not None:
            self._unload(prev)
        signal.signal(signal.SIGINT, old)
        summary = {"completed": self.n_done, "requests": self.n_requests, "generated_tokens": self.gen_tokens,
                   "cost_usd": round(self.cost_usd, 4),
                   "stopped_early": self.stop.is_set()}
        self.store.event(self.plan.run_name, "end", dumps(summary))
        return summary

    def _guarded(self, t: Trial):
        if self.stop.is_set():
            return
        try:
            self._execute(t)
        except Exception as e:  # never crash the whole run on one trial
            self.store.event(self.plan.run_name, "trial_exception", redact(f"{t.trial_id}: {type(e).__name__}: {e}")[:500])
