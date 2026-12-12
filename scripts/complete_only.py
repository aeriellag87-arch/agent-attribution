"""Compute the complete-only (omission-controlled) blocks for the free probe and merge them into
results.json without re-running the whole evaluation. Same code path as evaluate.run_all."""
import json
from pathlib import Path

from gurrthspracht.attribution.features import load_trials
from gurrthspracht.evaluation.evaluate import DBS, attribution_block

P = Path("experiments/results/results.json")
res = json.loads(P.read_text())
df = load_trials(DBS)
m = df[df.stage.isin(["A", "pilot"]) & (df.system_prompt_family == "neutral") & (df.retrieval == "none")
       & (df.postprocess == "none") & df.output_format.isin(["json_free", "prose"]) & df.valid]
blk = res["model_attribution"]["free_all"]
blk["complete_only"] = attribution_block(m[m.complete], "agent",
    families=["ordering", "ordering_intrinsic", "format", "ordering+format", "canonical"], do_open=False)
for c in sorted(m.condition.unique()):
    blk["complete_only_" + c] = attribution_block(m[m.complete & (m.condition == c)], "agent",
        families=["ordering", "ordering+format", "canonical"], do_perm=False, do_open=False)
P.write_text(json.dumps(res, indent=1, default=str))
for k in ["complete_only"] + ["complete_only_" + c for c in sorted(m.condition.unique())]:
    b = blk[k]
    print(k, "n=", b.get("n"), "k=", len(b.get("classes", [])))
    for f, v in b.get("families", {}).items():
        lr = v.get("logreg", {})
        print(f"  {f:18s} {lr.get('balanced_accuracy', 0):.3f} ci={lr.get('ci95')} batch={ {kk: round(vv,2) for kk,vv in (lr.get('batch') or {}).items()} }")
    if "permutation_ordering" in b: print("  perm", b["permutation_ordering"])
