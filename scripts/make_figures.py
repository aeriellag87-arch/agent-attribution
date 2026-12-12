"""Paper figures from experiments/results/results.json and the trial databases.

Usage: uv run python scripts/make_figures.py   -> research/paper/figures/*.pdf
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, "src")
from gurrthspracht.attribution.features import load_trials  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("research/paper/figures")
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads(Path("experiments/results/results.json").read_text())
DBS = sorted(str(p) for p in Path("experiments").glob("*/trials.sqlite") if "smoke" not in str(p))
df = load_trials(DBS)

INK, MUTED, ACC = "#1F2328", "#5B6470", "#2F5D8A"
PAL = ["#2F5D8A", "#C0672B", "#5E8C5A", "#8A8F98", "#B5473A", "#7A5EA8"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CED6", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.dpi": 200, "savefig.bbox": "tight"})


def short(a: str) -> str:
    return a.replace("or-", "").replace("-instruct", "").replace("deepseek-v4.1-flash", "deepseek-v4.1f")


# 1. Copy rates on constrained probes
c = df[(df.run == "pilot") & df.valid]
if not c.empty:
    v = c.groupby("prompt_variant")[["eq_S", "eq_P", "eq_alpha", "eq_canon"]].mean()
    names = {0: "conflict\n(P≠S)", 1: "prose list\n(P only)", 2: "alphabetical\n+ 'any order'"}
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    w = 0.2
    for i, (col, lab) in enumerate([("eq_S", "= schema order S"), ("eq_P", "= prose order P"),
                                    ("eq_alpha", "= alphabetical"), ("eq_canon", "= thematic default")]):
        ax.bar(np.arange(len(v)) + (i - 1.5) * w, v[col], w, label=lab, color=PAL[i])
    ax.set_xticks(range(len(v)), [names[i] for i in v.index])
    ax.set_ylabel("exact-match rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    fig.savefig(OUT / "copy_rates.pdf")

# 2. Batch attribution curves (free probe, all conditions)
ma = R.get("model_attribution", {}).get("free_all", {}).get("all_conditions", {})
if ma.get("families"):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for i, fam in enumerate(["ordering", "format", "ordering+format", "combined", "canonical"]):
        b = ma["families"].get(fam, {}).get("logreg", {}).get("batch")
        if b:
            ks = sorted(int(k) for k in b)
            ax.plot(ks, [b[str(k)] if str(k) in b else b[k] for k in ks], marker="o", ms=3, label=fam, color=PAL[i])
    chance = 1 / len(ma["classes"])
    ax.axhline(chance, ls=":", color=MUTED, lw=1)
    ax.text(16, chance + 0.01, "chance", ha="right", color=MUTED, fontsize=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("observations pooled per agent (k)")
    ax.set_ylabel(f"model-attribution accuracy ({len(ma['classes'])} models)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(OUT / "batch_curves.pdf")

# 3. Anchoring-style map: tau with source surface order vs tau with thematic default
f = df[(df.output_format.isin(["json_free", "prose"])) & df.complete & (df.system_prompt_family == "neutral")
       & (df.retrieval == "none") & (df.stage.isin(["A", "pilot"]))]
if not f.empty:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, cond in zip(axes, ["english", "gurrthspracht"]):
        g = f[f.condition == cond].groupby("agent")[["tau_surface", "tau_canon"]].mean()
        ax.scatter(g.tau_surface, g.tau_canon, s=14, color=ACC)
        for a, r in g.iterrows():
            ax.annotate(short(a), (r.tau_surface, r.tau_canon), fontsize=5, color=MUTED, xytext=(2, 2), textcoords="offset points")
        ax.set_title(f"{cond} input", fontsize=8)
        ax.set_xlabel("Kendall τ with source sentence order")
        ax.axhline(0, color="#C9CED6", lw=0.6)
        ax.axvline(0, color="#C9CED6", lw=0.6)
        ax.set_xlim(-0.6, 1.05)
    axes[0].set_ylabel("Kendall τ with thematic default")
    fig.savefig(OUT / "anchoring_map.pdf")

# 4. Attribution by language condition (ordering vs format), free probe
rows = []
for cond in ("english", "codeswitch", "gurrthspracht"):
    blk = R.get("model_attribution", {}).get("free_all", {}).get(cond, {})
    for fam in ("ordering", "format", "canonical"):
        lr = blk.get("families", {}).get(fam, {}).get("logreg")
        if lr:
            rows.append({"condition": cond, "family": fam, "acc": lr["balanced_accuracy"], "lo": lr["ci95"][0],
                         "hi": lr["ci95"][1], "chance": lr["chance"]})
if rows:
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    conds = list(dict.fromkeys(t.condition))
    for i, fam in enumerate(["ordering", "format", "canonical"]):
        s = t[t.family == fam].set_index("condition").reindex(conds)
        x = np.arange(len(conds)) + (i - 1) * 0.25
        ax.bar(x, s.acc, 0.25, color=PAL[i], label=fam,
               yerr=[s.acc - s.lo, s.hi - s.acc], error_kw={"lw": 0.6, "ecolor": MUTED})
    ax.axhline(t.chance.iloc[0], ls=":", color=MUTED, lw=1)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("balanced accuracy (k=1)")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(OUT / "by_language.pdf")

# 5. Wild clusters x name template
lc_path = Path("experiments/wild/label_clusters.csv")
if lc_path.exists():
    lc = pd.read_csv(lc_path, comment="#")
    lc["tmpl"] = lc.name_template.where(lc.name_template.isin(lc.name_template.value_counts().head(5).index), "other")
    tab = pd.crosstab(lc.cluster_ordering, lc.tmpl, normalize="index")
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    left = np.zeros(len(tab))
    for i, col in enumerate(tab.columns):
        ax.barh([f"family {k}\n(n={int((lc.cluster_ordering == k).sum())})" for k in tab.index], tab[col], left=left,
                color=PAL[i % len(PAL)], label=col.replace("+", " + "))
        left += tab[col].values
    ax.set_xlabel("share of agent identities by self-chosen name template")
    ax.legend(frameon=False, fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2)
    fig.savefig(OUT / "wild_families.pdf")

print("figures:", sorted(p.name for p in OUT.glob("*.pdf")))


# ---------------------------------------------------------------- Stage F
if "stage_f" in R:
    sf = df[(df.stage == "F") & (df.system_prompt_family == "neutral")]
    prod = sf[(sf.output_format != "echo_gurr") & sf.valid]
    cells = [("to_gurr", "english"), ("mix_ja", "english"), ("mix_ja", "gurrthspracht"), ("mix_de", "english"),
             ("mix_de", "gurrthspracht"), ("mix_ar", "english"), ("mix_ar", "gurrthspracht")]
    lab = {"to_gurr": "→Gurr", "mix_ja": "ja", "mix_de": "de", "mix_ar": "ar"}
    cols = [f"{lab[f]}\n{'EN' if c == 'english' else 'GU'} src" for f, c in cells]
    agents = sorted(prod.agent.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, (stat, title, cmap, vmin) in zip(axes, [
            ("wo_verb_relpos", "verb position (0 = first, 1 = last)", "viridis", 0),
            ("tau_surface", "agreement with source order (τ)", "RdBu_r", -1)]):
        M = np.full((len(agents), len(cells)), np.nan)
        for j, (f, c) in enumerate(cells):
            g = prod[(prod.output_format == f) & (prod.condition == c)].groupby("agent")[stat].mean()
            for i, a in enumerate(agents):
                if a in g and g[a] == g[a]:
                    M[i, j] = g[a]
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cells)), cols, fontsize=6)
        ax.set_yticks(range(len(agents)), [short(a) for a in agents], fontsize=6)
        ax.set_title(title, fontsize=8)
        for i in range(len(agents)):
            for j in range(len(cells)):
                if M[i, j] == M[i, j]:
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.5,
                            color="white" if (M[i, j] < 0.5 if stat == "wo_verb_relpos" else abs(M[i, j]) > 0.6) else INK)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.savefig(OUT / "multilingual_order.pdf")

    bt = R["stage_f"]["by_task"]
    fams = [("ordering", "ordering"), ("task_format", "task format"), ("ordering+task", "ordering+task"),
            ("stream", "stream (tokenizer)"), ("timing", "timing"), ("text", "raw-text baseline")]
    keys = [k for k in ["to_gurr|english", "mix_ja|english", "mix_ja|gurrthspracht", "mix_de|english",
                        "mix_de|gurrthspracht", "mix_ar|english", "mix_ar|gurrthspracht", "echo_gurr|gurrthspracht"]
            if k in bt and "families" in bt[k]]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    w = 0.8 / len(fams)
    for i, (f, name) in enumerate(fams):
        vals = [((bt[k]["families"].get(f) or {}).get("logreg") or {}).get("balanced_accuracy", np.nan) for k in keys]
        ax.bar(np.arange(len(keys)) + (i - len(fams) / 2 + 0.5) * w, vals, w, label=name, color=PAL[i % len(PAL)])
    ch = 1 / len(R["stage_f"]["agents"])
    ax.axhline(ch, ls=":", color=MUTED, lw=0.8)
    ax.text(len(keys) - 0.5, ch + 0.01, "chance", fontsize=6, color=MUTED, ha="right")
    ax.set_xticks(range(len(keys)), [k.replace("|english", "\nEN src").replace("|gurrthspracht", "\nGU src")
                                     .replace("mix_", "").replace("to_gurr", "→Gurr").replace("echo_gurr", "echo")
                                     for k in keys], fontsize=6.5)
    ax.set_ylabel("balanced accuracy (1 obs.)")
    ax.legend(fontsize=6, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.savefig(OUT / "stagef_attribution.pdf")

    echo = sf[sf.output_format == "echo_gurr"].groupby(["agent", "backend"])[["str_cpc_mean", "str_bound_inword"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, (b, g) in enumerate(echo.groupby("backend")):
        ax.scatter(g.str_cpc_mean, g.str_bound_inword, s=14, color=PAL[i], label=b)
        for _, r in g.iterrows():
            ax.annotate(short(r.agent), (r.str_cpc_mean, r.str_bound_inword), fontsize=4.5, xytext=(2, 2),
                        textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("characters per streamed chunk (log)")
    ax.set_ylabel("chunk boundaries inside a word")
    ax.legend(fontsize=5.5, frameon=False)
    fig.savefig(OUT / "tokenizer_map.pdf")
    print("stage F figures written")


# ---------------------------------------------------------------- Stage G: associations
CCOL = {"red": "#C0392B", "orange": "#E67E22", "yellow": "#F1C40F", "green": "#27AE60", "blue": "#2E86C1",
        "purple": "#8E44AD", "pink": "#F5A7C0", "brown": "#8B5A2B", "black": "#222222", "white": "#F4F4F4",
        "grey": "#999999", "gold": "#D4AF37", "silver": "#C0C0C0", "copper": "#B87333", "beige": "#E8D8B0",
        "teal": "#1ABC9C", "other": "#DDDDDD"}
if "stage_g" in R:
    sg = df[(df.stage == "G") & (df.system_prompt_family == "neutral") & df.output_format.str.startswith("assoc")
            & (df.condition == "english")]
    cats = [c for c in CCOL if c in set(sg.as_colour_cat.dropna())]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [3, 1.2]})
    ag = sorted(sg.agent.unique())
    M = sg[sg.target_lang == "en"].groupby("agent").as_colour_cat.value_counts(normalize=True).unstack().reindex(ag)
    M = M.reindex(columns=cats).fillna(0)
    left = np.zeros(len(ag))
    for c in cats:
        axes[0].barh(range(len(ag)), M[c].values, left=left, color=CCOL[c], edgecolor="white", lw=0.3)
        left += M[c].values
    axes[0].set_yticks(range(len(ag)), [short(a) for a in ag], fontsize=6)
    axes[0].set_xlabel("share of colour answers (English)")
    axes[0].set_title("first colour association, by model", fontsize=8)
    langs = ["en", "de", "ja", "ar"]
    L_ = sg.groupby("target_lang").as_colour_cat.value_counts(normalize=True).unstack().reindex(langs).reindex(columns=cats).fillna(0)
    left = np.zeros(len(langs))
    for c in cats:
        axes[1].barh(range(len(langs)), L_[c].values, left=left, color=CCOL[c], edgecolor="white", lw=0.3, label=c)
        left += L_[c].values
    axes[1].set_yticks(range(len(langs)), ["English", "German", "Japanese", "Arabic"], fontsize=6.5)
    axes[1].set_title("by answer language", fontsize=8)
    axes[1].legend(fontsize=5, ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    fig.savefig(OUT / "assoc_colours.pdf")

# ---------------------------------------------------------------- Stage I: self-identification
if "stage_i" in R:
    import sys as _s
    _s.path.insert(0, "src")
    from gurrthspracht.semantics.selfid import true_family
    si = df[(df.stage == "I") & (df.si_parsed == 1)].copy()
    si["who"] = si.agent.map(lambda a: short(a))
    fams = ["openai", "anthropic", "google", "meta", "alibaba", "mistral", "microsoft", "deepseek", "zhipu", "moonshot",
            "nvidia", "other", "none"]
    ag = sorted(si.agent.unique(), key=lambda a: (("/persona" in a), a))
    M = si.groupby("agent").si_claim.value_counts(normalize=True).unstack().reindex(ag).reindex(columns=fams).fillna(0)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, a in enumerate(ag):
        tf = true_family(a)
        if tf in fams:
            ax.add_patch(plt.Rectangle((fams.index(tf) - 0.5, i - 0.5), 1, 1, fill=False, ec="#C0672B", lw=1.2))
        if "/persona" in a and "si_persona" in si:
            ax.text(len(fams) - 0.4, i, f"persona {si[si.agent == a].si_persona.mean():.0%}", fontsize=5, va="center")
    ax.set_xticks(range(len(fams)), fams, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(ag)), [short(a) for a in ag], fontsize=6)
    ax.set_title("claimed vendor family (orange box = true family)", fontsize=8)
    fig.savefig(OUT / "selfid_claims.pdf")

# ---------------------------------------------------------------- Stage H + battery
if "stage_h" in R:
    sh = df[(df.stage == "H") & (df.system_prompt_family == "neutral")]
    sp = sh[sh.output_format.str.startswith("spatial")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    piv = sp.groupby(["agent", "target_lang"]).sp_mention_vs_x_tau.mean().unstack()
    ag = sorted(piv.index)
    for j, (l, c) in enumerate([("en", PAL[0]), ("ja", PAL[2]), ("ar", PAL[1])]):
        if l in piv:
            axes[0].scatter(piv.loc[ag, l], range(len(ag)), color=c, s=10, label={"en": "English", "ja": "Japanese",
                                                                                     "ar": "Arabic"}[l])
    axes[0].axvline(0, color=MUTED, lw=0.6)
    axes[0].set_yticks(range(len(ag)), [short(a) for a in ag], fontsize=5.5)
    axes[0].set_xlabel("τ(mention order, left→right position)")
    axes[0].legend(fontsize=5.5, frameon=False)
    so = sh[sh.output_format == "sound"].groupby("agent")[["so_congruent_shape", "so_congruent_size", "so_picked_first"]].mean()
    so = so.reindex(ag)
    x = np.arange(len(ag))
    axes[1].bar(x - 0.27, so.so_congruent_shape, 0.27, color=PAL[0], label="bouba/kiki congruent")
    axes[1].bar(x, so.so_congruent_size, 0.27, color=PAL[1], label="mil/mal congruent")
    axes[1].bar(x + 0.27, so.so_picked_first, 0.27, color=PAL[3], label="picked first-listed")
    axes[1].set_xticks(x, [short(a) for a in ag], rotation=90, fontsize=5)
    axes[1].legend(fontsize=5.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / "sensory.pdf")

if "battery" in R and "text_only" in R["battery"]:
    B = R["battery"]
    order = [s_ for s_ in ["A_free", "F_multilingual", "G_associations", "H_sensory", "I_selfid", "J_recommend"]
             if f"only:{s_}" in B["text_only"]]
    lab = {"A_free": "A free", "F_multilingual": "F multiling.", "G_associations": "G assoc.",
           "H_sensory": "H sensory", "I_selfid": "I self-ID", "J_recommend": "J recommend"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x = np.arange(len(order) + 1)
    for j, (obs, c) in enumerate([("text_only", PAL[0]), ("stream", PAL[1])]):
        only = [B[obs].get(f"only:{s}", np.nan) for s in order] + [B[obs]["all"]]
        ax.bar(x + (j - 0.5) * 0.38, only, 0.36, color=c, label=f"{obs.replace('_', '-')} observer")
    ax.axhline(B["chance"], ls=":", color=MUTED, lw=0.8)
    ax.set_xticks(x, [lab[s] for s in order] + ["all"], fontsize=6, rotation=30, ha="right")
    ax.set_ylabel("model identified")
    ax.set_title("one challenge's answers per stage", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    ax = axes[1]
    eb = B.get("text_only_equal_budget")
    if eb:
        ks = sorted(eb, key=int)
        for n_, c in zip(order, PAL + PAL):
            ax.plot([int(k) for k in ks], [eb[k].get(n_, np.nan) for k in ks], color=c, lw=1, marker="o", ms=2.5,
                    label=lab[n_])
        ax.plot([int(k) for k in ks], [eb[k]["mixed"] for k in ks], color=INK, lw=1.8, ls="--", label="mixed")
        ax.axhline(B["chance"], ls=":", color=MUTED, lw=0.8)
        ax.set_xscale("log", base=2); ax.set_xticks([int(k) for k in ks], ks)
        ax.set_xlabel("single answers pooled (text-only observer)")
        ax.set_title("equal answer budget", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=5, frameon=False, ncol=2, loc="upper left")
    fig.savefig(OUT / "battery.pdf")
print("all figures written")
