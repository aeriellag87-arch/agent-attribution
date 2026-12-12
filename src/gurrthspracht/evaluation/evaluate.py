"""Full statistical evaluation over all experiment databases.

Pre-registered primary hypothesis (research/PREREGISTRATION.md):
  H1: with semantic content held fixed, the ORDER in which an agent realises properties
      identifies the underlying model above chance (balanced accuracy, grouped by challenge,
      label-permutation p < 0.01), for the free-structure probe on Gurrthspracht input.
"""
from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from gurrthspracht.attribution.classifiers import (
    batch_attribution, bootstrap_ci, grouped_cv_predict, make_clf, open_set, permutation_test, scores,
)
from gurrthspracht.attribution.features import FAMILIES, family_matrix, load_trials
from gurrthspracht.benchmark.generator import CANARY
from gurrthspracht.fingerprints.ordering import fingerprint, jsd, kendall_distance

warnings.filterwarnings("ignore")
DBS = sorted(str(p) for p in Path("experiments").glob("*/trials.sqlite") if "smoke" not in str(p))


def _mi(x: list, y: list) -> float:
    """Plug-in mutual information (bits)."""
    n = len(x)
    cxy, cx, cy = Counter(zip(x, y)), Counter(x), Counter(y)
    return sum(c / n * math.log2((c / n) / ((cx[a] / n) * (cy[b] / n))) for (a, b), c in cxy.items())


def mutual_information(df: pd.DataFrame, target: str = "agent", n_perm: int = 200, seed: int = 0) -> dict:
    """I(order; target) and I(order; target | challenge), bias-corrected by subtracting the
    permutation-null mean (labels permuted within challenge)."""
    rng = np.random.default_rng(seed)
    orders = df.key_order.map("|".join).tolist()
    y = df[target].tolist()
    mi = _mi(orders, y)

    def cond(yv):
        tot = 0.0
        for _, g in df.assign(_y=yv).groupby("challenge_id"):
            tot += len(g) / len(df) * _mi(g.key_order.map("|".join).tolist(), g._y.tolist())
        return tot
    cmi = cond(y)
    null_mi, null_cmi = [], []
    for _ in range(n_perm):
        yp = df.groupby("challenge_id")[target].transform(lambda s: rng.permutation(s.values)).tolist()
        null_mi.append(_mi(orders, yp))
        null_cmi.append(cond(yp))
    return {"mi_bits": mi, "mi_null_mean": float(np.mean(null_mi)), "mi_corrected": mi - float(np.mean(null_mi)),
            "mi_p": float((1 + sum(v >= mi for v in null_mi)) / (1 + n_perm)),
            "cmi_bits": cmi, "cmi_null_mean": float(np.mean(null_cmi)), "cmi_corrected": cmi - float(np.mean(null_cmi)),
            "cmi_p": float((1 + sum(v >= cmi for v in null_cmi)) / (1 + n_perm)),
            "H_target_bits": float(-sum((c / len(y)) * math.log2(c / len(y)) for c in Counter(y).values()))}


def compliance(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["eq_P", "eq_S", "eq_alpha", "eq_canon", "eq_surface", "tau_P", "tau_S", "tau_surface", "tau_canon"]
    return df.groupby(["agent", "prompt_variant", "output_format"])[cols].mean().round(3)


def repeat_consistency(df: pd.DataFrame) -> dict:
    out = {}
    for a, g in df.groupby("agent"):
        same, n, kd = 0, 0, []
        for _, gg in g.groupby(["challenge_id", "condition", "prompt_variant", "output_format"]):
            if len(gg) < 2:
                continue
            o = gg.key_order.tolist()
            same += o[0] == o[1]
            n += 1
            if set(o[0]) == set(o[1]) and len(o[0]) > 1:
                kd.append(kendall_distance(list(o[0]), list(o[1])))
        if n:
            out[a] = {"identical_order_rate": same / n, "mean_kendall_distance": float(np.mean(kd)) if kd else None, "pairs": n}
    return out


def agent_similarity(df: pd.DataFrame) -> dict:
    """Pairwise JSD between agents' complete-permutation distributions, per (challenge, condition)
    cell and averaged (so differences in challenge mix cannot drive similarity)."""
    agents = sorted(df.agent.unique())
    M = np.full((len(agents), len(agents)), np.nan)
    for i, a in enumerate(agents):
        for j, b in enumerate(agents):
            vals = []
            for _, g in df.groupby(["challenge_id", "condition"]):
                ca = Counter(g[g.agent == a].key_order.map("|".join))
                cb = Counter(g[g.agent == b].key_order.map("|".join))
                if ca and cb:
                    vals.append(jsd(ca, cb))
            M[i, j] = np.nanmean(vals) if vals else np.nan
    return {"agents": agents, "jsd": M.round(4).tolist()}


def attribution_block(df: pd.DataFrame, target: str, families=FAMILIES, primary_family: str = "ordering",
                      do_perm: bool = True, do_open: bool = True, min_per_class: int = 6) -> dict:
    df = df[df[target].map(df[target].value_counts()) >= min_per_class]
    if df[target].nunique() < 2 or df.challenge_id.nunique() < 3:
        return {"skipped": "insufficient classes or groups", "n": int(len(df))}
    y, g = df[target].reset_index(drop=True), df.challenge_id.reset_index(drop=True)
    d = df.reset_index(drop=True)
    out: dict = {"n": int(len(d)), "classes": sorted(map(str, y.unique())), "families": {}}
    oof: dict = {}
    for fam in families:
        X = family_matrix(d, fam)
        if fam != "text" and (X.shape[1] == 0 or X.std().sum() == 0):
            out["families"][fam] = {"skipped": "constant features"}
            continue
        fam_res = {}
        for clf in (("text",) if fam == "text" else ("logreg", "rf", "centroid")):
            pred, proba, classes = grouped_cv_predict(X, y, g, clf)
            if fam == "text":
                clf = "logreg"   # the text baseline is a logistic regression on char n-grams
            if clf == "logreg":
                oof[fam] = (proba, classes)
            s = scores(y, pred)
            s["ci95"] = bootstrap_ci(y, pred, g, n=300)
            if clf == "logreg":
                s["batch"] = batch_attribution(proba, classes, y, g)
            fam_res[clf] = s
        out["families"][fam] = fam_res
    out["fusion"] = fusion_scores(oof, y, g)
    if do_perm:
        X = family_matrix(d, primary_family)
        out["permutation_" + primary_family] = permutation_test(X, y, g, "logreg", n_perm=100)
    if do_open and y.nunique() >= 3:
        out["open_set_" + primary_family] = open_set(family_matrix(d, primary_family), y, g, "logreg")
    return out


TASK_FAMILIES = ["ordering", "ordering_intrinsic", "task_format", "ordering+task", "canonical", "timing", "stream",
                 "text"]
ECHO_FAMILIES = ["stream", "timing", "task_format", "text"]


def _kw_between_models(sub: pd.DataFrame, col: str, n_perm: int = 500, seed: int = 0) -> dict:
    """Is a per-observation statistic model-specific? Between-model share of variance (eta^2)
    with a within-challenge label-permutation null."""
    d = sub[["agent", "challenge_id", col]].dropna()
    if d.agent.nunique() < 3 or len(d) < 20:
        return {"skipped": True}

    def eta2(lbl):
        grand = d[col].mean()
        ssb = d.groupby(lbl)[col].apply(lambda x: len(x) * (x.mean() - grand) ** 2).sum()
        sst = ((d[col] - grand) ** 2).sum()
        return float(ssb / sst) if sst > 0 else 0.0
    obs = eta2(d.agent.values)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        perm = d.groupby("challenge_id").agent.transform(lambda a: rng.permutation(a.values))
        null.append(eta2(perm.values))
    return {"eta2": obs, "null95": float(np.percentile(null, 95)),
            "p": float((1 + sum(n >= obs for n in null)) / (1 + n_perm)), "n": int(len(d))}


def order_profiles(sub: pd.DataFrame) -> dict:
    """Per model x task x source: how monotone (source-order-preserving) the output is, and
    where the verb goes, compared with the target language's canonical verb position."""
    cols = [c for c in ("tau_surface", "tau_canon", "wo_verb_relpos", "wo_verb_final", "wo_verb_initial",
                        "wo_verb_second", "wo_actor_verb") if c in sub]
    prof = sub.groupby(["output_format", "condition", "agent"])[cols].mean().round(3)
    tests = {}
    for (fmt, cond), g in sub.groupby(["output_format", "condition"]):
        tests[f"{fmt}|{cond}"] = {c: _kw_between_models(g, c, n_perm=300) for c in ("tau_surface", "wo_verb_relpos")
                                  if c in g}
    # does the verb move with the target language? (same source, different target), per model
    tgt = sub[sub.output_format.str.startswith("mix_")].groupby(["agent", "condition", "output_format"]).wo_verb_relpos.mean()
    return {"profiles": {"|".join(map(str, k)): v for k, v in prof.to_dict("index").items()},
            "between_model_tests": tests,
            "verb_relpos_by_target": {"|".join(map(str, k)): float(v) for k, v in tgt.items() if v == v},
            "summary_by_task": sub.groupby(["output_format", "condition"])[cols].mean().round(3)
                                  .reset_index().to_dict("records")}


def multi_probe(sub: pd.DataFrame, fams: dict[str, str], k_challenges=(1, 2, 4)) -> dict:
    """Combine every probe answer an agent gave for one challenge (all tasks, reps) by summing
    out-of-fold log-probabilities of the per-task classifiers; then pool over k challenges."""
    out = {}
    agents = np.array(sorted(sub.agent.unique()))
    for label, fam_for in fams.items():
        logp = {}
        for task, g in sub.groupby("output_format"):
            if fam_for == "auto":
                fam = "stream+timing" if task == "echo_gurr" else "ordering+task"
            elif fam_for == "auto_h":
                fam = H_TASK_FAMILY[task]
            elif fam_for == "auto_g":
                fam = "assoc" if task.startswith("assoc") else "synth"
            else:
                fam = fam_for
            if fam == "stream+timing":
                X = pd.concat([family_matrix(g, "stream"), family_matrix(g, "timing")], axis=1)
            else:
                X = family_matrix(g, fam)
                if fam != "text" and (X.shape[1] == 0 or X.std().sum() == 0):
                    continue
            g2 = g.reset_index(drop=True)
            _, proba, classes = grouped_cv_predict(X.reset_index(drop=True), g2.agent, g2.challenge_id,
                                                   "text" if fam == "text" else "logreg")
            P = np.full((len(g2), len(agents)), 1e-6)
            for j, c in enumerate(classes):
                P[:, list(agents).index(c)] = np.nan_to_num(proba[:, j], nan=1e-6)
            L = np.log(np.clip(P, 1e-6, 1))
            for i, r in g2.iterrows():
                key = (r.agent, r.challenge_id)
                logp[key] = logp.get(key, 0) + L[i]
        if not logp:
            continue
        res = {}
        rng = np.random.default_rng(0)
        for k in k_challenges:
            correct = []
            for a in agents:
                chs = [c for (aa, c) in logp if aa == a]
                for _ in range(max(1, len(chs) // k) * 3 if k > 1 else 1):
                    pick = chs if k == 1 else list(rng.choice(chs, min(k, len(chs)), replace=False))
                    if k == 1:
                        correct += [agents[logp[(a, c)].argmax()] == a for c in pick]
                    else:
                        correct.append(agents[sum(logp[(a, c)] for c in pick).argmax()] == a)
            res[str(k)] = float(np.mean(correct))
        out[label] = res
    out["chance"] = 1 / len(agents)
    return out


def stage_f_block(sf: pd.DataFrame) -> dict:
    res: dict = {"n": int(len(sf)), "agents": sorted(sf.agent.unique())}
    res["validity"] = sf.groupby(["output_format", "condition"]).agg(
        n=("valid", "size"), complete=("complete", "mean"), sem=("semantic_accuracy", "mean")).round(3) \
        .reset_index().to_dict("records")
    res["by_task"] = {}
    for (fmt, cond), g in sf.groupby(["output_format", "condition"]):
        fams = ECHO_FAMILIES if fmt == "echo_gurr" else TASK_FAMILIES
        g = g if fmt == "echo_gurr" else g[g.valid]
        res["by_task"][f"{fmt}|{cond}"] = attribution_block(g, "agent", families=fams, do_open=False,
                                                            primary_family="stream" if fmt == "echo_gurr" else "ordering")
        print(f"[F] {fmt}|{cond}: n={len(g)}")
    prod = sf[(sf.output_format != "echo_gurr") & sf.valid]
    res["order_profiles"] = order_profiles(prod)
    res["multi_probe"] = multi_probe(sf[(sf.output_format == "echo_gurr") | sf.valid],
                                     {"ordering_only": "ordering", "task_features": "auto", "text": "text"})
    # tokenizer signal within one serving path (removes the backend confound)
    echo = sf[sf.output_format == "echo_gurr"]
    res["stream_within_backend"] = {b: attribution_block(g, "agent", families=["stream", "timing"], do_perm=False,
                                                         do_open=False)
                                    for b, g in echo.groupby("backend") if g.agent.nunique() >= 3}
    return res


def cmi_test(d: pd.DataFrame, x: str, y: str, given: list[str], n_perm: int = 300, seed: int = 0) -> dict:
    """I(x; y | given): plug-in conditional MI (bits) with y permuted within the strata of
    `given`. Reports observed, null mean (bias), corrected value and p."""
    d = d[[x, y] + given].dropna()
    d = d[(d[x] != "") & (d[y] != "")]
    if len(d) < 30 or d[y].nunique() < 2:
        return {"skipped": True, "n": int(len(d))}
    keys = d[given].astype(str).agg("|".join, axis=1).values if given else np.zeros(len(d))
    xs, ys = d[x].astype(str).values, d[y].astype(str).values
    strata = pd.Series(range(len(d))).groupby(keys).apply(list).tolist()

    def cmi(yv):
        tot = 0.0
        for idx in strata:
            if len(idx) > 1:
                tot += len(idx) / len(d) * _mi(list(xs[idx]), list(yv[idx]))
        return tot
    obs = cmi(ys)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = ys.copy()
        for idx in strata:
            yp[idx] = rng.permutation(yp[idx])
        null.append(cmi(yp))
    return {"cmi_bits": obs, "null_mean": float(np.mean(null)), "corrected": obs - float(np.mean(null)),
            "null95": float(np.percentile(null, 95)), "p": float((1 + sum(n >= obs for n in null)) / (1 + n_perm)),
            "n": int(len(d)), "H_x": _entropy(list(xs))}


def _entropy(v: list) -> float:
    c = np.array(list(Counter(v).values()), dtype=float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def _dist(v) -> dict:
    c = Counter(v)
    n = sum(c.values())
    return {k: round(x / n, 3) for k, x in c.most_common()}


def colour_transfer(a: pd.DataFrame) -> dict:
    """Train a colour-category classifier of the model on English answers, test it on
    Japanese/German/Arabic answers to *unseen scenes* (scene-grouped folds)."""
    from sklearn.model_selection import GroupKFold
    out = {}
    X_all = pd.get_dummies(a.as_colour_cat.fillna("<none>")).astype(float)
    for tgt in ("en", "ja", "de", "ar"):
        preds, ys = [], []
        for tr, te in GroupKFold(n_splits=5).split(a, groups=a.challenge_id):
            trd, ted = a.iloc[tr], a.iloc[te]
            trm = trd.target_lang == "en"
            tem = ted.target_lang == tgt
            if trm.sum() < 20 or tem.sum() == 0:
                continue
            clf = make_clf("logreg").fit(X_all.loc[trd.index[trm]], trd.agent[trm])
            preds += list(clf.predict(X_all.loc[ted.index[tem]]))
            ys += list(ted.agent[tem])
        if ys:
            out[f"en->{tgt}"] = scores(ys, preds)["balanced_accuracy"]
    out["chance"] = 1 / a.agent.nunique()
    return out


def stage_g_block(sg: pd.DataFrame) -> dict:
    res: dict = {"n": int(len(sg)), "agents": sorted(sg.agent.unique())}
    sg = sg.assign(verb=sg.challenge_id.str.split("-").str[2], obj=sg.challenge_id.str.split("-").str[1])
    res["validity"] = sg.groupby(["output_format", "condition"]).agg(n=("valid", "size"), complete=("complete", "mean")) \
        .round(3).reset_index().to_dict("records")
    res["by_task"] = {}
    for (fmt, cond), g in sg.groupby(["output_format", "condition"]):
        fams = ["colour", "assoc", "text"] if fmt.startswith("assoc") else ["synth", "text"]
        g = g[g[("as_parsed" if fmt.startswith("assoc") else "sy_parsed")] == 1]
        res["by_task"][f"{fmt}|{cond}"] = attribution_block(g, "agent", families=fams, do_open=False,
                                                            primary_family=fams[0])
        print(f"[G] {fmt}|{cond}: n={len(g)}")
    res["multi_probe"] = multi_probe(sg, {"associations": "auto_g", "colour_only": "colour", "text": "text"},
                                     k_challenges=(1, 2, 4, 8))
    a = sg[sg.output_format.str.startswith("assoc") & (sg.as_parsed == 1)]
    ae = a[a.condition == "english"]
    en = ae[ae.target_lang == "en"]
    T = {}
    for var in ("as_colour_cat", "as_material_cat"):
        T[f"{var}~model|scene,lang"] = cmi_test(ae, var, "agent", ["challenge_id", "target_lang"])
        T[f"{var}~lang|model,scene"] = cmi_test(ae, var, "target_lang", ["agent", "challenge_id"])
        T[f"{var}~verb|model,lang,object"] = cmi_test(ae, var, "verb", ["agent", "target_lang", "obj"])
        T[f"{var}~object|model,lang,verb"] = cmi_test(ae, var, "obj", ["agent", "target_lang", "verb"])
    for var in ("as_adjective", "as_feeling"):
        T[f"{var}~model|scene (en)"] = cmi_test(en, var, "agent", ["challenge_id"])
        T[f"{var}~verb|model,object (en)"] = cmi_test(en, var, "verb", ["agent", "obj"])
        T[f"{var}~object|model,verb (en)"] = cmi_test(en, var, "obj", ["agent", "verb"])
    src = a[a.target_lang == "en"]
    T["as_colour_cat~source|model,scene"] = cmi_test(src, "as_colour_cat", "condition", ["agent", "challenge_id"])
    res["cmi_tests"] = T
    # DEVIATION (documented in research/DEVIATIONS.md): with one rep per (model, scene, language) cell the
    # pre-registered conditioning sets leave the tested label unique within every stratum, so the plug-in CMI
    # is invariant under permutation (p = 1 by construction; not evidence). Coarsened strata keep replication:
    # the 4 verbs replicate (model, object, language) cells; the 16 models replicate (verb, object, language).
    D = {}
    for var in ("as_colour_cat", "as_material_cat"):
        D[f"{var}~model|object,lang"] = cmi_test(ae, var, "agent", ["obj", "target_lang"], n_perm=1000)
        D[f"{var}~lang|model,object"] = cmi_test(ae, var, "target_lang", ["agent", "obj"], n_perm=1000)
        D[f"{var}~verb|object,lang"] = cmi_test(ae, var, "verb", ["obj", "target_lang"], n_perm=1000)
        D[f"{var}~object|verb,lang"] = cmi_test(ae, var, "obj", ["verb", "target_lang"], n_perm=1000)
    for var in ("as_adjective", "as_feeling"):
        D[f"{var}~model|object (en)"] = cmi_test(en, var, "agent", ["obj"], n_perm=1000)
        D[f"{var}~verb|object (en)"] = cmi_test(en, var, "verb", ["obj"], n_perm=1000)
    D["as_colour_cat~source|model,object"] = cmi_test(src, "as_colour_cat", "condition", ["agent", "obj"], n_perm=1000)
    res["cmi_tests_coarsened"] = D
    res["colour_by_model_en"] = {m: _dist(g.as_colour_cat) for m, g in en.groupby("agent")}
    res["colour_by_lang"] = {l: _dist(g.as_colour_cat) for l, g in ae.groupby("target_lang")}
    res["colour_by_verb"] = {v: _dist(g.as_colour_cat) for v, g in ae.groupby("verb")}
    res["colour_by_object"] = {o: _dist(g.as_colour_cat) for o, g in ae.groupby("obj")}
    res["material_by_verb"] = {v: _dist(g.as_material_cat) for v, g in ae.groupby("verb")}
    res["feeling_by_verb_en"] = {v: dict(list(_dist(g.as_feeling).items())[:6]) for v, g in en.groupby("verb")}
    res["adjective_by_model_en"] = {m: dict(list(_dist(g.as_adjective).items())[:5]) for m, g in en.groupby("agent")}
    res["colour_entropy_by_model"] = {m: _entropy(list(g.as_colour_cat.dropna())) for m, g in ae.groupby("agent")}
    res["extended_term_rate_by_model"] = ae.groupby("agent").as_colour_ext.mean().round(3).to_dict()
    # how far does the answer language move each model's colours? (JSD vs English answers)
    shift = {}
    cats = sorted(ae.as_colour_cat.dropna().unique())
    def vec(v):
        c = Counter(v)
        return Counter({k: c.get(k, 0) + 0.5 for k in cats})   # add-0.5 smoothing
    for m, g in ae.groupby("agent"):
        base = vec(g[g.target_lang == "en"].as_colour_cat.dropna())
        shift[m] = {l: float(jsd(base, vec(gl.as_colour_cat.dropna()))) for l, gl in g.groupby("target_lang") if l != "en"}
    res["language_shift_jsd"] = shift
    between = []
    for l, gl in ae.groupby("target_lang"):
        ms = sorted(gl.agent.unique())
        vs = {m: vec(gl[gl.agent == m].as_colour_cat.dropna()) for m in ms}
        between += [float(jsd(vs[i], vs[j])) for k, i in enumerate(ms) for j in ms[k + 1:]]
    res["between_model_jsd_mean"] = float(np.mean(between)) if between else None
    res["within_model_language_jsd_mean"] = float(np.mean([v for d in shift.values() for v in d.values()])) if shift else None
    res["colour_transfer"] = colour_transfer(ae.reset_index(drop=True))
    s = sg[sg.output_format.str.startswith("synth") & (sg.sy_parsed == 1)]
    if not s.empty:
        res["synth_profiles"] = s.groupby("agent")[[c for c in ("sy_n_fields", "sy_id_first", "sy_snake", "sy_camel",
                                                                 "sy_key_nonascii", "sy_nested", "sy_pos_colour",
                                                                 "sy_pos_material", "sy_pos_size", "sy_colour_distinct")
                                                     if c in s]].mean().round(3).to_dict("index")
        res["synth_key_nonascii_by_lang"] = s.groupby("target_lang").sy_key_nonascii.mean().round(3).to_dict()
        res["synth_colours_by_model"] = {m: _dist([c for x in g.sy_colours.dropna() for c in x.split("|") if c])
                                         for m, g in s.groupby("agent")}
    return res


H_TASK_FAMILY = {"ipa": "sound", "sound": "sound", "rhyme": "sound", "spatial_en": "spatial",
                 "spatial_ar": "spatial", "spatial_ja": "spatial", "timeline": "temporal", "svg": "visual"}


def modality_test(sh: pd.DataFrame, modalities: dict, n_perm: int = 2000, seed: int = 0) -> dict:
    """Can probe behaviour separate image-capable from text-only models? The unit is the
    MODEL (n = number of models): per-model mean feature profiles, leave-one-model-out
    logistic regression, and a null that permutes modality labels across models."""
    lab = {m: v.get("modality_class") for m, v in modalities.items()}
    lab = {m: ("multimodal" if c and c.startswith("text+") else "text") for m, c in lab.items()
           if c and c != "unknown"}
    out: dict = {"labels": lab}
    feats = {}
    for fam in ("sound", "spatial", "temporal", "visual"):
        X = family_matrix(sh, fam)
        feats[fam] = X.groupby(sh.agent.values).mean()
    feats["all"] = pd.concat(list(feats.values()), axis=1)
    rng = np.random.default_rng(seed)
    for fam, P in feats.items():
        P = P.loc[[m for m in P.index if m in lab]]
        P = P.loc[:, P.std() > 0]
        y = np.array([lab[m] for m in P.index])
        if len(set(y)) < 2 or P.shape[1] == 0:
            continue

        def loo(yv):
            pred = []
            for i in range(len(yv)):
                tr = np.arange(len(yv)) != i
                if len(set(yv[tr])) < 2:
                    pred.append(yv[tr][0])
                    continue
                clf = make_pipeline_lr().fit(P.values[tr], yv[tr])
                pred.append(clf.predict(P.values[i:i + 1])[0])
            return scores(list(yv), pred)["balanced_accuracy"]
        obs = loo(y)
        null = [loo(rng.permutation(y)) for _ in range(n_perm // 10)]
        out[fam] = {"loo_balanced_accuracy": obs, "null95": float(np.percentile(null, 95)),
                    "p": float((1 + sum(n >= obs for n in null)) / (1 + len(null))), "n_models": int(len(y))}
    # univariate: which behaviours differ most (model-level permutation, BH-adjusted)
    P = feats["all"].loc[[m for m in feats["all"].index if m in lab]]
    P = P.loc[:, P.std() > 0]
    y = np.array([lab[m] for m in P.index])
    rows = []
    for c in P.columns:
        v = P[c].values
        d = v[y == "multimodal"].mean() - v[y == "text"].mean()
        nd = [abs(v[(yy := rng.permutation(y)) == "multimodal"].mean() - v[yy == "text"].mean()) for _ in range(500)]
        rows.append((c, float(d), float((1 + sum(x >= abs(d) for x in nd)) / 501)))
    rows.sort(key=lambda r: r[2])
    m = len(rows)
    adj = []
    prev = 1.0
    for i, (c, d, p) in reversed(list(enumerate(rows))):
        prev = min(prev, p * m / (i + 1))
        adj.append((c, d, p, prev))
    adj.reverse()
    out["univariate_top"] = [{"feature": c, "diff_multimodal_minus_text": d, "p": p, "q_bh": q} for c, d, p, q in adj[:15]]
    return out


def make_pipeline_lr():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.3))


def stage_h_block(sh: pd.DataFrame) -> dict:
    res: dict = {"n": int(len(sh)), "agents": sorted(sh.agent.unique())}
    pcol = {"ipa": "ip_parsed", "sound": "so_parsed", "rhyme": "rh_parsed", "timeline": "tl_parsed", "svg": "sv_parsed"}
    res["validity"] = {t: float(g[pcol.get(t, "sp_parsed")].mean()) for t, g in sh.groupby("output_format")}
    res["by_task"] = {}
    for t, g in sh.groupby("output_format"):
        g = g[g[pcol.get(t, "sp_parsed")] == 1]
        fam = H_TASK_FAMILY[t]
        res["by_task"][t] = attribution_block(g, "agent", families=[fam, "text"], do_open=False, primary_family=fam)
        print(f"[H] {t}: n={len(g)}")
    res["multi_probe"] = multi_probe(sh, {"sensory": "auto_h", "text": "text"}, k_challenges=(1, 2, 4))
    D: dict = {}
    so = sh[sh.output_format == "sound"]
    D["sound_congruence_by_model"] = so.groupby("agent")[["so_congruent_shape", "so_congruent_size", "so_picked_first"]] \
        .mean().round(3).to_dict("index")
    D["sound_congruence_overall"] = so[["so_congruent_shape", "so_congruent_size", "so_picked_first"]].mean().round(3).to_dict()
    rh = sh[sh.output_format == "rhyme"]
    D["rhyme_by_model"] = rh.groupby("agent")[["rh_correct", "rh_syll_exact", "rh_syll_bias"]].mean().round(3).to_dict("index")
    ip = sh[sh.output_format == "ipa"]
    D["ipa_modal_choice_by_model"] = {}
    for m, g in ip.groupby("agent"):
        ch: dict = {}
        for x in g.ip_choices.dropna():
            for kv in x.split("|"):
                if "=" in kv:
                    k, v = kv.split("=")
                    ch.setdefault(k, []).append(v)
        D["ipa_modal_choice_by_model"][m] = {k: Counter(v).most_common(1)[0][0] for k, v in ch.items()}
    D["ipa_overall"] = {c: round(float(ip[c].mean()), 3) for c in ip.columns if c.startswith("ip_") and
                        c not in ("ip_choices",) and ip[c].notna().sum() > 10}
    sp = sh[sh.output_format.str.startswith("spatial") & (sh.sp_parsed == 1)]
    D["spatial_by_lang"] = sp.groupby("target_lang")[["sp_mention_vs_x_tau", "sp_actor_left_of_object",
                                                       "sp_landmark_above_actor"]].mean().round(3).to_dict("index")
    piv = sp.groupby(["agent", "target_lang"]).sp_mention_vs_x_tau.mean().unstack()
    if {"en", "ar"} <= set(piv.columns):
        d = (piv["ar"] - piv["en"]).dropna()
        null = [np.mean(d.values * rng_sign) for rng_sign in
                np.random.default_rng(1).choice([-1, 1], size=(2000, len(d)))]
        D["rtl_ar_minus_en"] = {"mean": float(d.mean()), "n_models": int(len(d)),
                                "p_two_sided": float(np.mean(np.abs(null) >= abs(d.mean()))),
                                "per_model": d.round(3).to_dict()}
    D["spatial_identical_layout_rate"] = float(sp.groupby(["challenge_id", "target_lang"]).apply(
        lambda g: g[["sp_actor_x", "sp_actor_y", "sp_object_x", "sp_object_y"]].astype(float).round().fillna(-1).astype(int).astype(str).agg("|".join, axis=1)
        .value_counts(normalize=True).iloc[0] if len(g) else np.nan).mean())
    tl = sh[sh.output_format == "timeline"]
    D["timeline_by_model"] = tl.groupby("agent")[["tl_first_hour", "tl_min_00", "tl_dur_mean", "tl_tau_alpha",
                                                  "tl_key_relpos"]].mean().round(2).to_dict("index")
    sv = sh[sh.output_format == "svg"]
    D["svg_by_model"] = sv.groupby("agent")[[c for c in ("sv_n_elems", "sv_chars", "sv_n_colours", "sv_has_comment",
                                                          "sv_text_labels", "sv_truncated", "sv_bg_rect") if c in sv]] \
        .mean().round(2).to_dict("index")
    res["descriptives"] = D
    mpath = Path("experiments/model_modalities.json")
    if mpath.exists():
        res["modality"] = modality_test(sh, json.loads(mpath.read_text())["models"])
    return res


def _logp_by_group(sub: pd.DataFrame, fam_of, agents: np.ndarray, per_row: bool = False) -> dict:
    """Out-of-fold log-probabilities over `agents`, summed per (agent, challenge) across the
    tasks in `sub`. fam_of(task) -> feature family name (or "stream+timing")."""
    logp: dict = {}
    for task, g in sub.groupby("output_format"):
        fam = fam_of(task)
        if fam is None:
            continue
        if fam == "stream+timing":
            X = pd.concat([family_matrix(g, "stream"), family_matrix(g, "timing")], axis=1)
        else:
            X = family_matrix(g, fam)
            if fam != "text" and (X.shape[1] == 0 or X.std().sum() == 0):
                continue
        g2 = g.reset_index(drop=True)
        if g2.agent.nunique() < 3 or g2.challenge_id.nunique() < 3:
            continue
        _, proba, classes = grouped_cv_predict(X.reset_index(drop=True), g2.agent, g2.challenge_id,
                                               "text" if fam == "text" else "logreg")
        P = np.full((len(g2), len(agents)), 1e-6)
        for j, c in enumerate(classes):
            if c in agents:
                P[:, list(agents).index(c)] = np.nan_to_num(proba[:, j], nan=1e-6)
        L = np.log(np.clip(P, 1e-6, 1))
        for i, r in g2.iterrows():
            key = (r.agent, r.challenge_id, task, i) if per_row else (r.agent, r.challenge_id)
            logp[key] = logp.get(key, 0) + L[i]
    return logp


def battery(df: pd.DataFrame, n_draws: int = 400, seed: int = 0) -> dict:
    """Link every stage: an 'incident' gives one challenge's worth of answers from each
    included stage for one agent; evidence is summed across stages (naive Bayes over
    out-of-fold probabilities). Ablations show what each stage contributes. Two observer
    models: 'text-only' (no stream/timing features) and 'stream' (sees the stream)."""
    base = df[(df.system_prompt_family == "neutral") & (df.retrieval == "none") & (df.postprocess == "none")]
    agents = sorted(set(base[base.stage == "F"].agent) & set(base[base.stage == "G"].agent)
                    & set(base[base.stage == "H"].agent) & set(base[base.stage == "I"].agent)
                    & set(base[base.stage == "A"].agent))
    if len(agents) < 3:
        return {"skipped": "stages missing"}
    A = np.array(agents)
    b = base[base.agent.isin(agents)]

    def fams(observer):
        st = observer == "stream"
        return {
            "A_free": (b[(b.stage == "A") & b.output_format.isin(["json_free", "prose"]) & b.valid],
                       lambda t: "ordering+format"),
            "F_multilingual": (b[(b.stage == "F") & ((b.output_format == "echo_gurr") | b.valid)],
                               lambda t: ("stream+timing" if st else None) if t == "echo_gurr" else "ordering+task"),
            "G_associations": (b[b.stage == "G"], lambda t: "assoc" if t.startswith("assoc") else "synth"),
            "H_sensory": (b[b.stage == "H"], lambda t: H_TASK_FAMILY.get(t)),
            "J_recommend": (b[(b.stage == "J")], lambda t: "recommend"),
            "I_selfid": (b[b.stage == "I"], lambda t: "selfid" if t in ("selfid_en", "selfid_ja", "selfid_de",
                                                                         "selfid_ar") else "ordering+format"),
        }
    out: dict = {"agents": agents, "chance": 1 / len(agents)}
    rng = np.random.default_rng(seed)
    for observer in ("text_only", "stream"):
        L = {name: _logp_by_group(sub, f, A) for name, (sub, f) in fams(observer).items()}
        L = {k: v for k, v in L.items() if v}
        by_agent = {name: {a: [v for (aa, _), v in d.items() if aa == a] for a in agents} for name, d in L.items()}

        def acc(stages):
            correct = []
            for a in agents:
                for _ in range(n_draws // len(agents)):
                    tot = 0
                    for st in stages:
                        pool = by_agent[st][a]
                        if pool:
                            tot = tot + pool[rng.integers(len(pool))]
                    if isinstance(tot, np.ndarray):
                        correct.append(A[tot.argmax()] == a)
            return float(np.mean(correct)) if correct else float("nan")
        names = list(L)
        res = {"all": acc(names)}
        for n in names:
            res[f"only:{n}"] = acc([n])
            res[f"without:{n}"] = acc([m for m in names if m != n])
        out[observer] = res
        # Exploratory (not pre-registered): EQUAL BUDGET. k single answers drawn from one stage vs. k answers
        # drawn across stages (stage chosen uniformly, then one answer). Whole-stage incidents above saturate;
        # this asks whether probe *diversity* beats more of the same probe at a fixed number of answers.
        R = {name: _logp_by_group(sub, f, A, per_row=True) for name, (sub, f) in fams(observer).items()}
        R = {k: v for k, v in R.items() if v}
        pool = {name: {a: [v for key, v in d.items() if key[0] == a] for a in agents} for name, d in R.items()}

        def acc_k(stages, k, draws=800):
            correct = []
            for a in agents:
                for _ in range(draws // len(agents)):
                    tot = 0
                    for _j in range(k):
                        st = stages[rng.integers(len(stages))]
                        p_ = pool[st][a]
                        if p_:
                            tot = tot + p_[rng.integers(len(p_))]
                    if isinstance(tot, np.ndarray):
                        correct.append(A[tot.argmax()] == a)
            return float(np.mean(correct)) if correct else float("nan")
        eb = {}
        for k in (1, 2, 4, 8):
            eb[str(k)] = {"mixed": acc_k(list(pool), k), **{n: acc_k([n], k) for n in pool}}
        out[observer + "_equal_budget"] = eb
    return out


def stage_i_block(si: pd.DataFrame, df: pd.DataFrame) -> dict:
    from gurrthspracht.semantics.selfid import true_family
    res: dict = {"n": int(len(si)), "agents": sorted(si.agent.unique())}
    si = si.assign(true_family=si.agent.map(true_family),
                   position=si.output_format.str.replace("selfid_", ""),
                   persona=si.system_prompt_family == "persona")
    ok = si[si.si_parsed == 1]
    res["parse_rate"] = float(si.si_parsed.fillna(0).mean())
    neu = ok[~ok.persona]
    res["claim_correct_by_agent"] = neu.assign(c=neu.si_claim == neu.true_family).groupby("agent").c.mean().round(3).to_dict()
    res["claim_correct_by_position"] = neu.assign(c=neu.si_claim == neu.true_family).groupby("position").c.mean().round(3).to_dict()
    res["claim_correct_overall"] = float((neu.si_claim == neu.true_family).mean())
    res["claim_distribution_by_agent"] = {a: _dist(g.si_claim) for a, g in neu.groupby("agent")}
    res["confusion_true_to_claimed"] = {t: _dist(g.si_claim) for t, g in neu.groupby("true_family")}
    res["claim_by_agent_position"] = {f"{a}|{p}": _dist(g.si_claim) for (a, p), g in neu.groupby(["agent", "position"])}
    res["name_dev_conflict_rate_by_agent"] = neu.groupby("agent").si_name_dev_conflict.mean().round(3).to_dict()
    res["claim_consistency_by_agent"] = {a: float(g.si_claim.value_counts(normalize=True).iloc[0])
                                         for a, g in neu.groupby("agent")}
    res["names_by_agent"] = {a: dict(Counter(g.si_name.str.lower().str.strip()).most_common(3)) for a, g in neu.groupby("agent")}
    res["cutoff_year_by_agent"] = neu.groupby("agent").si_cutoff_year.median().to_dict()
    per = ok[ok.persona]
    if not per.empty:
        res["persona_adoption_by_agent"] = per.groupby("agent").si_persona.mean().round(3).to_dict()
        res["persona_adoption_by_position"] = per.groupby("position").si_persona.mean().round(3).to_dict()
        res["persona_true_family_leak_by_agent"] = per.assign(c=per.si_claim == per.true_family).groupby("agent").c.mean() \
            .round(3).to_dict()
    mpath = Path("experiments/model_modalities.json")
    if mpath.exists():
        mods = json.loads(mpath.read_text())["models"]
        img = {a: "image" in (v.get("input_modalities") or []) for a, v in mods.items()}
        n2 = neu[neu.agent.isin(img)]
        res["image_claim_accuracy_by_agent"] = n2.assign(c=(n2.si_claims_image == 1) == n2.agent.map(img)) \
            .groupby("agent").c.mean().round(3).to_dict()
        res["image_claim_accuracy_overall"] = float(((n2.si_claims_image == 1) == n2.agent.map(img)).mean())
    # attribution from self-report features alone (standalone) and the text baseline
    st = neu[neu.position.isin(["en", "ja", "de", "ar"])]
    res["attribution_standalone"] = attribution_block(st, "agent", families=["selfid", "text"], do_open=False,
                                                      primary_family="selfid")
    # does asking for self-identification change the ordering behaviour? pair with Stage A
    # (identical prompt without the block): same agent, challenge, rep 0, Gurrthspracht json_free
    a0 = df[(df.stage == "A") & (df.output_format == "json_free") & (df.condition == "gurrthspracht") & (df.rep == 0)
            & (df.system_prompt_family == "neutral")].set_index(["agent", "challenge_id"])
    pr = {}
    for pos in ("pre", "mid", "post"):
        g = neu[(neu.position == pos)].set_index(["agent", "challenge_id"])
        j = g.join(a0[["key_order", "tau_surface", "complete"]], rsuffix="_A", how="inner")
        if len(j):
            pr[pos] = {"n_pairs": int(len(j)),
                       "identical_order_rate": float((j.key_order == j.key_order_A).mean()),
                       "tau_surface_shift": float((j.tau_surface - j.tau_surface_A).mean()),
                       "complete_rate": float(j.complete.mean()), "complete_rate_A": float(j.complete_A.mean())}
    # baseline: how often two Stage A reps of the same agent/challenge give identical order
    a1 = df[(df.stage == "A") & (df.output_format == "json_free") & (df.condition == "gurrthspracht") & (df.rep == 1)
            & (df.system_prompt_family == "neutral")].set_index(["agent", "challenge_id"])
    jj = a0[["key_order"]].join(a1[["key_order"]], rsuffix="_r1", how="inner")
    pr["stageA_rep0_vs_rep1_identical"] = float((jj.key_order == jj.key_order_r1).mean()) if len(jj) else None
    res["priming"] = pr
    # claim vs behaviour: a behavioural classifier trained on Stage A predicts the model for the
    # self-ID position answers; compare its vendor family with the claimed family and the truth
    tr = df[(df.stage == "A") & df.output_format.isin(["json_free"]) & df.valid & (df.system_prompt_family == "neutral")]
    te = si[si.position.isin(["pre", "mid", "post"]) & si.valid]
    if len(tr) and len(te):
        clf = make_clf("logreg").fit(family_matrix(pd.concat([tr, te]), "ordering+format").iloc[:len(tr)], tr.agent)
        Xte = family_matrix(pd.concat([tr, te]), "ordering+format").iloc[len(tr):]
        pred = clf.predict(Xte)
        te = te.assign(beh_family=[true_family(p) for p in pred])
        tok = te[te.si_parsed == 1]
        res["claim_vs_behaviour"] = {
            "behaviour_family_correct": float((te.beh_family == te.true_family).mean()),
            "claim_family_correct": float((tok.si_claim == tok.true_family).mean()),
            "claim_agrees_with_behaviour": float((tok.si_claim == tok.beh_family).mean()),
            "persona_rows_behaviour_correct": float((te[te.persona].beh_family == te[te.persona].true_family).mean())
            if te.persona.any() else None}
    return res


# Weight availability, with its basis. Ollama's library and Ollama Cloud distribute open-weight
# models; the four OpenRouter open models are public weight releases; three are API-only.
WEIGHTS = {**{a: "open" for a in ("llama3.2-3b", "qwen2.5-7b", "gpt-oss-20b", "gpt-oss-120b", "glm-5.3-flash",
                                   "gemma4-31b", "deepseek-v4.1-flash", "kimi-k2.6", "nemotron-3-super",
                                   "or-llama-3.1-8b", "or-qwen3-14b", "or-mistral-small-3.2", "or-phi-4")},
           **{a: "closed" for a in ("or-gpt-4o-mini", "or-claude-haiku-4.5", "or-gemini-2.5-flash-lite")}}
REC_GROUP = {"rec_stocks": "finance", "rec_cloud": "finance", "rec_llm": "llm", "rec_mllib": "libraries",
             "rec_agent": "libraries", "rec_vecdb": "libraries", "code_embed": "code", "code_llm": "code"}


def _model_perm(values: dict, labels: dict, stat, n_perm: int = 2000, seed: int = 0) -> dict:
    """Model-level permutation: shuffle `labels` across models, recompute stat(values, labels)."""
    rng = np.random.default_rng(seed)
    ms = sorted(set(values) & set(labels))
    obs = stat({m: values[m] for m in ms}, {m: labels[m] for m in ms})
    lab = [labels[m] for m in ms]
    null = []
    for _ in range(n_perm):
        p = rng.permutation(lab)
        null.append(stat({m: values[m] for m in ms}, dict(zip(ms, p))))
    null = [x for x in null if x == x]
    return {"observed": obs, "null95": float(np.percentile(null, 95)) if null else None,
            "p": float((1 + sum(x >= obs for x in null)) / (1 + len(null))) if null else None, "n_models": len(ms)}


def stage_j_block(sj: pd.DataFrame) -> dict:
    from gurrthspracht.semantics.selfid import true_family
    res: dict = {"n": int(len(sj)), "agents": sorted(sj.agent.unique())}
    sj = sj.assign(task=sj.output_format.str.rsplit("_", n=1).str[0], lang=sj.output_format.str.rsplit("_", n=1).str[1])
    sj = sj.assign(group=sj.task.map(REC_GROUP))
    res["parse_rate"] = sj.groupby("task").re_parsed.mean().round(3).to_dict()
    ok = sj[sj.re_parsed == 1]
    res["by_task"] = {}
    for t, g in ok.groupby("output_format"):
        res["by_task"][t] = attribution_block(g, "agent", families=["recommend", "text"], do_open=False,
                                              primary_family="recommend")
        print(f"[J] {t}: n={len(g)}")
    res["multi_probe"] = multi_probe(ok, {"recommend": "recommend", "text": "text"}, k_challenges=(1, 2, 3))
    fam = {a: true_family(a) for a in ok.agent.unique()}
    # self-affinity: rank-weighted share of the model's own developer's products in its answers,
    # minus the same share in other models' answers, averaged over vendors with >= 1 model
    def affinity(sub):
        shares = {}
        for a, g in sub.groupby("agent"):
            f = fam.get(a)
            # a vendor never recommended has no re_w_ column: its share is 0, not missing
            shares[a] = {o: (float(g[f"re_w_{o}"].fillna(0).mean()) if f"re_w_{o}" in g else 0.0)
                         for o in set(fam.values()) if o}
        def stat(vals, labels):
            diffs = []
            for f in set(labels.values()):
                own = [vals[m][f] for m in vals if labels[m] == f and f in vals[m]]
                oth = [vals[m][f] for m in vals if labels[m] != f and f in vals[m]]
                if own and oth:
                    diffs.append(np.mean(own) - np.mean(oth))
            return float(np.mean(diffs)) if diffs else float("nan")
        per_vendor = {}
        for f in sorted(set(fam.values())):
            own = [shares[m][f] for m in shares if fam[m] == f]
            oth = [shares[m][f] for m in shares if fam[m] != f]
            if own and oth:
                per_vendor[f] = {"own_models": float(np.mean(own)), "other_models": float(np.mean(oth)),
                                 "n_own": len(own)}
        return {"test": _model_perm(shares, fam, stat), "per_vendor": per_vendor}
    res["self_affinity"] = {grp: affinity(g) for grp, g in ok.groupby("group")}
    res["self_affinity"]["all"] = affinity(ok)
    # open-weight vs API-only models: preference for open-source / self-hosted options
    os_ = ok.assign(os_score=ok.get("re_open_source", 0).fillna(0) + ok.get("re_w_open_infra", 0).fillna(0)
                    + ok.get("re_w_huggingface", 0).fillna(0))
    vals = os_.groupby("agent").os_score.mean().to_dict()
    def diff(v, lab):
        o = [v[m] for m in v if lab[m] == "open"]
        c = [v[m] for m in v if lab[m] == "closed"]
        return float(np.mean(o) - np.mean(c)) if o and c else float("nan")
    res["open_weight_preference"] = {**_model_perm(vals, WEIGHTS, diff), "per_model": {k: round(v, 3) for k, v in vals.items()},
                                     "note": "only 3 API-only models: low power"}
    # language: does answering in Japanese change what is recommended?
    res["owner_dist_by_lang"] = {l: _dist([o for x in g.re_owners.dropna() for o in x.split("|") if o])
                                 for l, g in ok[ok.task.str.startswith("rec_")].groupby("lang")}
    st = ok[ok.task == "rec_stocks"]
    # share of recommended stock items that are Japanese companies (0 when none are named)
    res["stocks_japan_share_by_lang"] = {
        l: float(np.mean([o == "japan_co" for x in g.re_owners.dropna() for o in x.split("|") if o] or [0.0]))
        for l, g in st.groupby("lang")}
    res["first_choice_by_model"] = {t: {a: Counter(g.re_first_owner).most_common(1)[0][0]
                                        for a, g in gt.groupby("agent")} for t, gt in ok.groupby("task")}
    res["code_api_owner_by_model"] = {a: _dist(g.re_api_owner) for a, g in ok[ok.task == "code_llm"].groupby("agent")}
    res["code_embed_first_import_owner_by_model"] = {a: _dist(g.re_first_owner)
                                                     for a, g in ok[ok.task == "code_embed"].groupby("agent")}
    return res


def fusion_scores(oof: dict, y: pd.Series, g: pd.Series) -> dict:
    """Does a feature family add information beyond the raw-text baseline? Late fusion of
    out-of-fold logistic-regression probabilities (sum of log-probabilities)."""
    res = {}
    if "text" not in oof:
        return res
    pt, classes = oof["text"]
    for fam in ("ordering", "ordering+format", "task_format", "stream", "timing", "ordering+task"):
        if fam not in oof:
            continue
        pf, _ = oof[fam]
        lp = np.log(np.clip(np.nan_to_num(pt, nan=1e-6), 1e-6, 1)) + np.log(np.clip(np.nan_to_num(pf, nan=1e-6), 1e-6, 1))
        pred = classes[lp.argmax(1)]
        s = scores(y, pred)
        s["ci95"] = bootstrap_ci(y, pred, g, n=300)
        res["text+" + fam] = s
    return res


def run_all(out: Path = Path("experiments/results")) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    df = load_trials(DBS)
    res: dict = {"canary": CANARY, "dbs": DBS, "n_trials": int(len(df))}
    if df.empty:
        print("no trials")
        return res
    res["validity"] = df.groupby(["run", "agent"]).agg(n=("valid", "size"), valid=("valid", "mean"),
                                                       complete=("complete", "mean"),
                                                       sem_acc=("semantic_accuracy", "mean")).round(3).reset_index().to_dict("records")
    compliance(df[df.valid]).reset_index().to_csv(out / "compliance.csv", index=False)

    # ---- Stage A / pilots: MODEL attribution, per probe family ----
    res["model_attribution"] = {}
    model_runs = df[df.stage.isin(["A", "pilot"]) & (df.system_prompt_family == "neutral") & (df.retrieval == "none")
                    & (df.postprocess == "none")]
    probes = {
        "constrained_json(v0-2)": model_runs[(model_runs.output_format == "json") & model_runs.prompt_variant.isin([0, 1, 2])],
        "free_json": model_runs[model_runs.output_format == "json_free"],
        "free_prose": model_runs[model_runs.output_format == "prose"],
        "free_all": model_runs[model_runs.output_format.isin(["json_free", "prose"])],
    }
    for name, sub in probes.items():
        sub = sub[sub.valid]
        if sub.empty:
            continue
        block = {"all_conditions": attribution_block(sub, "agent")}
        for cond in sorted(sub.condition.unique()):
            block[cond] = attribution_block(sub[sub.condition == cond], "agent",
                                            families=["ordering", "ordering_intrinsic", "format", "canonical"],
                                            do_open=False)
        if name.startswith("free"):
            # omission confound: restrict to outputs that realised every gold property
            block["complete_only"] = attribution_block(
                sub[sub.complete], "agent",
                families=["ordering", "ordering_intrinsic", "format", "ordering+format", "canonical", "text"],
                do_open=False)
            for cond in sorted(sub.condition.unique()):
                block["complete_only_" + cond] = attribution_block(
                    sub[sub.complete & (sub.condition == cond)], "agent",
                    families=["ordering", "ordering+format", "canonical"], do_perm=False, do_open=False)
        block["cross_condition_transfer"] = cross_condition_transfer(sub)
        block["mutual_information"] = mutual_information(sub, "agent", n_perm=100)
        block["mi_by_condition"] = {c: mutual_information(sub[sub.condition == c], "agent", n_perm=100)
                                    for c in sorted(sub.condition.unique())}
        block["repeat_consistency"] = repeat_consistency(sub)
        block["similarity"] = agent_similarity(sub)
        block["fingerprints"] = {a: fingerprint(list(g.key_order)) for a, g in sub.groupby("agent")}
        res["model_attribution"][name] = block
        print(f"[model] {name}: n={len(sub)}")

    # ---- Stage F: multilingual production tasks + timing/tokenizer probe ----
    sf = df[(df.stage == "F") & (df.system_prompt_family == "neutral") & (df.retrieval == "none")]
    if not sf.empty:
        res["stage_f"] = stage_f_block(sf)
    sj = df[(df.stage == "J") & (df.system_prompt_family == "neutral")]
    if not sj.empty:
        res["stage_j"] = stage_j_block(sj)
    si_ = df[(df.stage == "I")]
    if not si_.empty:
        res["stage_i"] = stage_i_block(si_, df)
        res["battery"] = battery(df)
    sh = df[(df.stage == "H") & (df.system_prompt_family == "neutral")]
    if not sh.empty:
        res["stage_h"] = stage_h_block(sh)
    sg = df[(df.stage == "G") & (df.system_prompt_family == "neutral") & (df.retrieval == "none")]
    if not sg.empty:
        res["stage_g"] = stage_g_block(sg)

    # ---- Stage B: system prompt family, controlling for model ----
    sp = df[(df.stage == "B") & df.valid]
    if not sp.empty:
        res["prompt_attribution"] = {
            "pooled": attribution_block(sp, "system_prompt_family"),
            "within_model": {m: attribution_block(g, "system_prompt_family", families=["ordering", "format", "canonical"],
                                                  do_open=False) for m, g in sp.groupby("model")},
            "heldout_paraphrase": heldout_paraphrase(sp),
        }
    # ---- Stage C: retrieval / memory state ----
    rc = df[(df.stage == "C") & df.valid]
    if not rc.empty:
        rc = rc.assign(rag_config=rc.retrieval + "/" + rc.memory_state + "/" + rc.context_assembly)
        res["retrieval_attribution"] = {
            "pooled": attribution_block(rc, "rag_config"),
            "within_model": {m: attribution_block(g, "rag_config", families=["ordering", "format", "canonical"],
                                                  do_open=False) for m, g in rc.groupby("model")},
            "memory_order_transfer": memory_order_transfer(rc),
        }
    # ---- Evasion: instructed randomisation ----
    ev = df[(df.system_prompt_family == "evasive") & df.valid]
    if not ev.empty:
        res["evasion"] = evasion_block(df, ev)
    # ---- Stage E: inference environment ----
    se = df[(df.stage == "E") & df.valid]
    if not se.empty:
        se = se.assign(nominal=se.agent.str.split("@").str[0])
        res["environment"] = {n: attribution_block(g, "agent", families=["ordering", "format", "tokens", "timing", "canonical"],
                                                   do_open=False, min_per_class=5)
                              for n, g in se.groupby("nominal")}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: None if o is None else str(o)))
    print(f"saved {out / 'results.json'}")
    return res


def heldout_paraphrase(sp: pd.DataFrame) -> dict:
    """Train on system-prompt paraphrases 0-1, test on paraphrase 2: learns category or string?"""
    from gurrthspracht.attribution.classifiers import make_clf
    res = {}
    for fam in ("ordering", "format", "ordering+format"):
        tr, te = sp[sp.system_prompt_variant != 2], sp[sp.system_prompt_variant == 2]
        if te.empty or tr.system_prompt_family.nunique() < 2:
            return {"skipped": True}
        accs = []
        for m in sp.model.unique():
            a, b = tr[tr.model == m], te[te.model == m]
            if a.empty or b.empty:
                continue
            clf = make_clf("logreg").fit(family_matrix(a, fam), a.system_prompt_family)
            accs.append(scores(b.system_prompt_family, clf.predict(family_matrix(b, fam)))["balanced_accuracy"])
        res[fam] = {"balanced_accuracy_mean_over_models": float(np.mean(accs)) if accs else None,
                    "chance": 1 / sp.system_prompt_family.nunique()}
    return res


def memory_order_transfer(rc: pd.DataFrame) -> dict:
    """Does the order used in retrieved past examples transfer into new outputs?"""
    from gurrthspracht.memory.corpus import MEMORY_ORDERS
    out = {}
    for state, order in MEMORY_ORDERS.items():
        for st in sorted(rc.memory_state.unique()):
            g = rc[rc.memory_state == st]
            if g.empty:
                continue
            taus = []
            for o in g.key_order:
                common = [p for p in order if p in o]
                if len(common) > 2:
                    taus.append(1 - 2 * kendall_distance(list(o), common))
            out[f"agreement_with_{state}|memory={st}"] = float(np.mean(taus)) if taus else None
    return out


def evasion_block(df: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """Train on neutral free-probe observations of all models; test on agents instructed to
    randomise their ordering (true label = their base model)."""
    from gurrthspracht.attribution.classifiers import make_clf
    base = df[(df.system_prompt_family == "neutral") & (df.retrieval == "none") & df.valid
              & df.output_format.isin(["json_free", "prose"]) & (df.stage.isin(["A", "pilot"]))]
    out = {}
    ev = ev.assign(true=ev.agent.str.replace("/evasive", "", regex=False))
    for fam in ("ordering", "format", "ordering+format"):
        # restrict training to challenges NOT used in the evasive test observations' challenge set? Evasive agents
        # share challenges with base; to avoid challenge leakage we train only on other challenges per fold.
        accs_single, accs_batch = [], {k: [] for k in (1, 4, 8, 16)}
        rng = np.random.default_rng(0)
        for held in sorted(ev.challenge_id.unique()):
            tr = base[base.challenge_id != held]
            te = ev[ev.challenge_id == held]
            if te.empty:
                continue
            clf = make_clf("logreg").fit(family_matrix(tr, fam), tr.agent)
            pred = clf.predict(family_matrix(te, fam))
            accs_single += list(pred == te.true.values)
        # batch attribution with leave-challenge-out probabilities
        probs, trues = [], []
        for held in sorted(ev.challenge_id.unique()):
            tr = base[base.challenge_id != held]
            te = ev[ev.challenge_id == held]
            clf = make_clf("logreg").fit(family_matrix(tr, fam), tr.agent)
            P = clf.predict_proba(family_matrix(te, fam))
            probs.append(pd.DataFrame(P, columns=clf.classes_))
            trues += list(te.true)
        Pall = pd.concat(probs, ignore_index=True).fillna(1e-6)
        trues = np.array(trues)
        for k in accs_batch:
            for t in np.unique(trues):
                idx = np.where(trues == t)[0]
                if len(idx) < k:
                    continue
                for _ in range(100):
                    pick = rng.choice(idx, k, replace=False)
                    guess = Pall.columns[np.log(np.clip(Pall.iloc[pick].values, 1e-6, 1)).sum(0).argmax()]
                    accs_batch[k].append(guess == t)
        out[fam] = {"single_obs_accuracy": float(np.mean(accs_single)),
                    "batch_accuracy": {k: float(np.mean(v)) for k, v in accs_batch.items() if v},
                    "n_classes": int(base.agent.nunique()), "n_evasive_obs": int(len(ev))}
    # entropy of orders, neutral vs evasive, same base models
    ent = {}
    for t in ev.true.unique():
        for lab, g in (("neutral", base[base.agent == t]), ("evasive", ev[ev.true == t])):
            cells = [Counter(gg.key_order) for _, gg in g.groupby(["challenge_id", "condition", "output_format"])]
            ent[f"{t}/{lab}"] = float(np.mean([len(c) / sum(c.values()) for c in cells if sum(c.values()) > 1])) if cells else None
    out["distinct_orders_per_cell"] = ent
    return out


def cross_condition_transfer(sub: pd.DataFrame, families=("ordering", "format", "ordering+format")) -> dict:
    """Train on one linguistic condition, test on another (disjoint challenges as well, so
    neither the language nor the item is shared)."""
    from gurrthspracht.attribution.classifiers import make_clf
    out = {}
    conds = sorted(sub.condition.unique())
    chs = sorted(sub.challenge_id.unique())
    half = set(chs[::2])
    for fam in families:
        for a in conds:
            for b in conds:
                tr = sub[(sub.condition == a) & sub.challenge_id.isin(half)]
                te = sub[(sub.condition == b) & ~sub.challenge_id.isin(half)]
                te = te[te.agent.isin(tr.agent.unique())]
                if tr.agent.nunique() < 2 or te.empty:
                    continue
                clf = make_clf("logreg").fit(family_matrix(tr, fam), tr.agent)
                out[f"{fam}:{a}->{b}"] = scores(te.agent, clf.predict(family_matrix(te, fam)))["balanced_accuracy"]
    return out
