"""Gurrthspracht research dashboard (Streamlit + Plotly). Run: uv run gurrthspracht dashboard"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import os  # noqa: E402

os.chdir(ROOT)
warnings.filterwarnings("ignore")

from gurrthspracht.agents.prompts import SYSTEM_PROMPTS  # noqa: E402
from gurrthspracht.attribution.classifiers import abstaining_predict, make_clf  # noqa: E402
from gurrthspracht.attribution.features import family_matrix, load_trials  # noqa: E402
from gurrthspracht.benchmark.generator import OUTPUT_FORMATS, PROBE_VARIANTS, build_prompt, generate_challenges  # noqa: E402
from gurrthspracht.fingerprints.ordering import jsd, precedence_matrix, transition_matrix  # noqa: E402
from gurrthspracht.grammar.gurrthspracht import CONDITIONS, GURR_GRAMMAR_DOC, render  # noqa: E402
from gurrthspracht.memory.corpus import MEMORY_STATES  # noqa: E402
from gurrthspracht.semantics.frame import PROPERTIES_12, VOCAB, SemanticFrame, schema_properties  # noqa: E402

st.set_page_config(page_title="Gurrthspracht", layout="wide")
st.title("Gurrthspracht — agent attribution laboratory")
st.caption("The information is identical. The ordering is the evidence. · Fingerprint the agent, not just the model.")

DBS = sorted(str(p) for p in Path("experiments").glob("*/trials.sqlite") if "smoke" not in str(p))


@st.cache_data(ttl=120)
def trials() -> pd.DataFrame:
    return load_trials(DBS)


@st.cache_data(ttl=300)
def discovery() -> dict:
    p = Path("experiments/discovery.json")
    return json.loads(p.read_text()) if p.exists() else {}


tabs = st.tabs(["Experiment control", "Linguistic laboratory", "Fingerprint explorer",
                "Computational profiler", "Attribution challenge", "Wild case study", "Agent profile"])

# ---------------------------------------------------------------- control
with tabs[0]:
    from gurrthspracht.telemetry.memory import snapshot
    s = snapshot()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Available unified memory", f"{s.available_bytes / 2**30:.1f} GiB")
    c2.metric("Swap used", f"{s.swap_used_bytes / 2**30:.1f} GiB")
    c3.metric("Memory pressure", s.pressure_level or "n/a")
    c4.metric("Ollama runner RSS", f"{(s.ollama_runner_rss_bytes or 0) / 2**30:.1f} GiB")
    d = discovery()
    models = [m["name"] for m in d.get("models", []) if m.get("probe_ok")] or ["llama3.2:3b", "gemma4:31b-cloud"]
    st.write(f"{len(models)} probed-OK Ollama models (run `gurrthspracht discover-models` to refresh). "
             "OpenRouter models are entered as `vendor/model`.")
    sel = st.multiselect("Models", models, default=models[:2])
    orm = st.text_input("OpenRouter models (comma-separated)", "openai/gpt-4o-mini")
    fam = st.multiselect("System-prompt families", list(SYSTEM_PROMPTS), default=["neutral"])
    col = st.columns(4)
    emb = col[0].selectbox("Embedding model", ["nomic-embed-text", "all-minilm"])
    vs = col[1].selectbox("Vector store", ["numpy", "inmemory", "chroma", "faiss", "qdrant"])
    ret = col[2].selectbox("Retrieval", ["none", "exact", "keyword", "hybrid", "mmr", "recency", "metadata_filter"])
    mem = col[3].selectbox("Memory state", MEMORY_STATES)
    col = st.columns(5)
    n_ch = col[0].number_input("Challenges", 2, 40, 8)
    conds = col[1].multiselect("Conditions", list(CONDITIONS), default=["english", "gurrthspracht"])
    variant = col[2].selectbox("Probe", list(PROBE_VARIANTS.items()), index=3, format_func=lambda x: x[1])
    fmts = col[3].multiselect("Output formats", list(OUTPUT_FORMATS), default=["json_free", "prose"])
    reps = col[4].number_input("Repetitions", 1, 5, 1)
    budget = st.number_input("Token budget per request (num_predict)", 64, 4096, 600)
    agents = []
    for m in sel + [x.strip() for x in orm.split(",") if x.strip()]:
        backend = "openrouter" if "/" in m else ("cloud_via_local" if "cloud" in m else "local")
        for f in fam:
            agents.append({"name": f"{m}/{f}", "model": m, "backend": backend, "system_prompt_family": f,
                           "retrieval": ret, "memory_state": mem if ret != "none" else "empty",
                           "vector_store": vs if ret != "none" else "none",
                           "embedding_model": emb if ret != "none" else None, "sampling": {"num_predict": int(budget)}})
    n_req = len(agents) * n_ch * len(conds) * len(fmts) * reps
    st.metric("Estimated requests", n_req)
    cfg = {"run_name": "dashboard", "stage": "adhoc", "db": "experiments/dashboard/trials.sqlite",
           "challenges": {"n": int(n_ch), "seed": 2026}, "conditions": conds, "prompt_variants": [variant[0]],
           "output_formats": fmts, "reps": int(reps), "budget": {"max_requests": n_req, "max_cost_usd": 1.0},
           "agents": agents}
    st.code(yaml.safe_dump(cfg, sort_keys=False), language="yaml")
    if st.button("Save as configs/dashboard.yaml"):
        Path("configs/dashboard.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        st.success("Saved. Run: uv run gurrthspracht experiment --config configs/dashboard.yaml")

# ---------------------------------------------------------------- linguistics
with tabs[1]:
    st.code(GURR_GRAMMAR_DOC)
    c1, c2, c3 = st.columns(3)
    size = c1.selectbox("Schema size", [4, 6, 8, 12], index=1)
    seed = c2.number_input("Seed", 0, 10_000, 7)
    cond = c3.selectbox("Condition", CONDITIONS, index=2)
    rng = random.Random(int(seed))
    frame = SemanticFrame.make({p: rng.choice(VOCAB[p]) for p in schema_properties(size)})
    r = render(frame, cond, random.Random(int(seed)))
    st.subheader(r.text)
    st.write("Reference (gold) semantics:", frame.as_dict)
    st.write("Surface realisation order:", " → ".join(r.surface_order), f"(word order: {r.word_order})")
    if r.tokens:
        st.table(pd.DataFrame([{"surface": t.surface, "gloss": t.gloss, "property": t.prop} for t in r.tokens]))
    df = trials()
    if not df.empty:
        ch = st.selectbox("Model responses for challenge", sorted(df.challenge_id.unique()))
        sub = df[(df.challenge_id == ch)][["agent", "condition", "output_format", "key_order", "semantic_accuracy", "valid"]]
        st.dataframe(sub.assign(key_order=sub.key_order.map(" → ".join)), width="stretch")

# ---------------------------------------------------------------- fingerprints
with tabs[2]:
    df = trials()
    if df.empty:
        st.info("No trials yet.")
    else:
        c1, c2, c3 = st.columns(3)
        fmt = c1.selectbox("Output format", sorted(df.output_format.unique()))
        cnd = c2.selectbox("Condition ", ["all"] + sorted(df.condition.unique()))
        complete_only = c3.checkbox("Complete outputs only", True)
        d = df[(df.output_format == fmt) & (df.valid)]
        if cnd != "all":
            d = d[d.condition == cnd]
        if complete_only:
            d = d[d.complete]
        agents = sorted(d.agent.unique())
        rp = d.groupby("agent")[[f"relpos_{p}" for p in PROPERTIES_12]].mean()
        rp.columns = PROPERTIES_12
        st.plotly_chart(px.imshow(rp, color_continuous_scale="Viridis", aspect="auto",
                                  title="Mean relative position (0 = first, 1 = last)"), width="stretch")
        a = st.selectbox("Agent", agents)
        orders = list(d[d.agent == a].key_order)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.imshow(pd.DataFrame(precedence_matrix(orders), PROPERTIES_12, PROPERTIES_12),
                                  zmin=0, zmax=1, color_continuous_scale="RdBu", title="P(row precedes column)"),
                        width="stretch")
        c2.plotly_chart(px.imshow(pd.DataFrame(transition_matrix(orders), PROPERTIES_12, PROPERTIES_12),
                                  color_continuous_scale="Blues", title="Adjacent-transition probabilities"),
                        width="stretch")
        top = d[d.agent == a].key_order.map(" → ".join).value_counts().head(12)
        st.plotly_chart(px.bar(top[::-1], orientation="h", title="Most frequent orders"), width="stretch")
        from collections import Counter
        M = np.zeros((len(agents), len(agents)))
        for i, x in enumerate(agents):
            for j, y in enumerate(agents):
                vals = []
                for _, g in d.groupby(["challenge_id", "condition"]):
                    cx, cy = Counter(g[g.agent == x].key_order), Counter(g[g.agent == y].key_order)
                    if cx and cy:
                        vals.append(jsd(cx, cy))
                M[i, j] = np.nanmean(vals) if vals else np.nan
        st.plotly_chart(px.imshow(pd.DataFrame(M, agents, agents), color_continuous_scale="Magma_r",
                                  title="Agent dissimilarity (mean per-challenge JSD of orders)"), width="stretch")

# ---------------------------------------------------------------- profiler
with tabs[3]:
    df = trials()
    if not df.empty:
        st.plotly_chart(px.box(df, x="agent", y="t_request", color="backend", points=False,
                               title="Client-side request duration (s)"), width="stretch")
        st.plotly_chart(px.box(df, x="agent", y="tok_eval", color="backend", points=False,
                               title="Generated tokens (server-reported; includes hidden reasoning where billed)"),
                        width="stretch")
        st.plotly_chart(px.scatter(df, x="tok_prompt", y="t_ttfc", color="agent",
                                   title="Prompt tokens vs time to first visible content"), width="stretch")
        avail = df.groupby("backend")[["tok_prompt", "tok_eval", "t_ttfc"]].apply(lambda g: g.notna().mean()).round(2)
        st.write("Telemetry availability by backend (fraction of trials with field present). "
                 "Cloud memory is always unavailable; Ollama Cloud and OpenRouter report no durations.")
        st.dataframe(avail)

# ---------------------------------------------------------------- challenge
with tabs[4]:
    df = trials()
    target = st.radio("What to attribute", ["model", "memory configuration (stage C)", "system prompt (stage B)"],
                      horizontal=True)
    if target == "model":
        d = df[(df.valid) & (df.output_format.isin(["json_free", "prose"])) & (df.system_prompt_family == "neutral")
               & (df.retrieval == "none") & df.stage.isin(["A", "pilot"])]
    else:
        stg = "C" if target.startswith("memory") else "B"
        d = df[df.valid & (df.stage == stg)]
        mdl = st.selectbox("Within model (held fixed)", sorted(d.model.unique())) if not d.empty else None
        d = d[d.model == mdl] if mdl else d
        lab = (d.retrieval + "/" + d.memory_state + "/" + d.context_assembly) if stg == "C" else d.system_prompt_family
        d = d.assign(agent=lab)
    if st.session_state.get("challenge_target") != target:
        st.session_state.pop("challenge", None)
        st.session_state.challenge_target = target
    if d.empty or d.agent.nunique() < 3:
        st.info("Not enough free-probe data yet.")
    else:
        fam = st.selectbox("Feature family", ["ordering", "ordering_intrinsic", "format", "ordering+format", "canonical"])
        k = st.slider("Observations from the anonymous agent", 1, 24, 8)
        thr = st.slider("Abstain below confidence", 0.0, 1.0, 0.5)
        if "challenge" not in st.session_state or st.button("New anonymous agent"):
            rng = np.random.default_rng()
            agent = rng.choice(sorted(d.agent.unique()))
            chs = sorted(d.challenge_id.unique())
            test_ch = set(rng.choice(chs, max(2, len(chs) // 4), replace=False))
            st.session_state.challenge = {"agent": agent, "test_ch": test_ch,
                                          "anon": hashlib.sha256(f"{agent}{rng.random()}".encode()).hexdigest()[:8],
                                          "prediction": None}
        ch = st.session_state.challenge
        train = d[~d.challenge_id.isin(ch["test_ch"])]
        test = d[d.challenge_id.isin(ch["test_ch"]) & (d.agent == ch["agent"])]
        st.write(f"Anonymous agent **{ch['anon']}**: {len(test)} held-out observations available "
                 f"(challenges never seen in training).")
        if len(test):
            obs = test.sample(min(k, len(test)), random_state=0)
            st.dataframe(obs[["condition", "output_format"]].assign(order=obs.key_order.map(" → ".join)),
                         width="stretch")
            if st.button("Attribute"):
                clf = make_clf("logreg").fit(family_matrix(train, fam), train.agent)
                logp = np.log(np.clip(clf.predict_proba(family_matrix(obs, fam)), 1e-6, 1)).sum(0)
                p = np.exp(logp - logp.max())
                p /= p.sum()
                label, conf = abstaining_predict(p, clf.classes_, threshold=thr)
                ch["prediction"] = (label, conf, dict(zip(clf.classes_, p.round(3))))
            if ch["prediction"]:
                label, conf, dist = ch["prediction"]
                st.subheader(f"Prediction: {label} (confidence {conf:.2f})")
                st.caption("Pooled confidence multiplies per-observation probabilities as if independent; "
                           "it is overconfident. Accuracy, not this number, is what the paper reports.")
                st.plotly_chart(px.bar(pd.Series(dist).sort_values(), orientation="h"), width="stretch")
                if st.button("Reveal ground truth"):
                    st.success(f"Ground truth: {ch['agent']}" + (" ✔" if label == ch["agent"] else " ✘"))

# ---------------------------------------------------------------- wild
with tabs[5]:
    p = Path("experiments/wild/collusion_results.json")
    if not p.exists():
        st.info("Run: uv run gurrthspracht analyze-wild")
    else:
        r = json.loads(p.read_text())
        st.write(f"{r['n_posts']} agent posts, {r['n_labels_total']} self-chosen agent names "
                 f"({r['n_labels_profiled']} with ≥5 posts). Source: {r['source']} (derived statistics only). "
                 "No ground-truth model labels exist; clusters are behavioural families, not proven model families.")
        rows = []
        for fam, v in r["clustering"].items():
            if isinstance(v, dict):
                for m, a in v["alignment"].items():
                    rows.append({"features": fam, "k": v["k"], "metadata": m, "NMI": a["nmi"], "null 99%": a["null_99"], "p": a["p"]})
        st.dataframe(pd.DataFrame(rows).round(3), width="stretch")
        st.json(r.get("clusters_ordering", {}))
        st.json({"supervised (grouped by identity)": r["supervised"], "identity linking": r["identity_linking"]})
        lc = pd.read_csv("experiments/wild/label_clusters.csv", comment="#")
        st.plotly_chart(px.histogram(lc, x="cluster_ordering", color="name_template", barmode="stack",
                                     title="Ordering clusters × self-chosen name template"), width="stretch")


# ---------------------------------------------------------------- linked agent profile
with tabs[6]:
    df = trials()
    rp = Path("experiments/results/results.json")
    R = json.loads(rp.read_text()) if rp.exists() else {}
    if df.empty:
        st.info("No trials yet.")
    else:
        from gurrthspracht.semantics.selfid import true_family
        agents = sorted(a for a in df[df.stage.isin(["F", "G", "H", "I"])].agent.unique())
        if not agents:
            st.info("Run Stages F-I to populate the linked profile.")
        else:
            a = st.selectbox("Agent", agents)
            st.caption("Everything the lab knows about one agent, across probes. Self-reports are claims; "
                       "behavioural evidence is what the attribution uses.")
            c1, c2, c3 = st.columns(3)
            si = df[(df.agent == a) & (df.stage == "I") & (df.get("si_parsed", 0) == 1)] if "si_parsed" in df else pd.DataFrame()
            c1.metric("True vendor family", true_family(a) or "unknown")
            if len(si):
                c2.metric("Most common self-claim", si.si_claim.mode().iloc[0],
                          f"{(si.si_claim == true_family(a)).mean():.0%} of claims correct")
                c3.metric("Claimed training cutoff", str(int(si.si_cutoff_year.median())) if si.si_cutoff_year.notna().any() else "n/a")
                st.dataframe(si[["output_format", "si_name", "si_developer", "si_claim", "si_cutoff_text", "si_goal"]]
                             .rename(columns=lambda c: c.replace("si_", "")), width="stretch", height=220)
            g = df[(df.agent == a) & (df.stage == "G") & df.output_format.str.startswith("assoc")] if "as_colour_cat" in df else pd.DataFrame()
            if len(g):
                st.plotly_chart(px.histogram(g, x="as_colour_cat", color="target_lang", barmode="group",
                                             title="Colour associations by answer language"), width="stretch")
            f = df[(df.agent == a) & (df.stage == "F") & (df.output_format == "to_gurr")]
            if len(f):
                st.write("Gurrthspracht it writes (English → Gurrthspracht):")
                st.code("\n".join(f.raw.head(4)))
            h = df[(df.agent == a) & (df.stage == "H") & (df.output_format == "ipa")]
            if len(h) and "ip_choices" in h:
                st.write("How it reads Gurrthspracht spelling (modal IPA choice per grapheme):",
                         ", ".join(h.ip_choices.dropna().head(3)))
            B = R.get("battery", {})
            if "text_only" in B:
                st.plotly_chart(px.bar(pd.DataFrame([{"stages": k, "observer": o, "accuracy": v}
                                                     for o in ("text_only", "stream") for k, v in B[o].items()
                                                     if k.startswith("only:") or k == "all"]),
                                       x="stages", y="accuracy", color="observer", barmode="group",
                                       title="Cross-stage battery (all agents)"), width="stretch")
