"""Write research/paper/numbers.tex: every number quoted in the paper, generated from results.

Usage: uv run python scripts/make_macros.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from gurrthspracht.attribution.features import load_trials  # noqa: E402

warnings.filterwarnings("ignore")
R = json.loads(Path("experiments/results/results.json").read_text())
W = json.loads(Path("experiments/wild/collusion_results.json").read_text())
RS = json.loads(Path("experiments/retrieval/retrieval_study.json").read_text())
DBS = sorted(str(p) for p in Path("experiments").glob("*/trials.sqlite") if "smoke" not in str(p))
df = load_trials(DBS, only_ok=False)
M: dict[str, str] = {}


def put(name, v, fmt="{:.2f}"):
    M[name] = fmt.format(v) if isinstance(v, (int, float, np.floating)) and v is not None else str(v)


def get(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


put("NTrials", int(len(df)), "{:,}")
put("NTrialsOK", int(df.ok.sum()), "{:,}")
cost = 0.0
for db in DBS:
    for (r,) in sqlite3.connect(db).execute("SELECT result_json FROM trials WHERE backend='openrouter'"):
        cost += float((json.loads(r).get("server") or {}).get("cost_usd") or 0)
put("ORCost", cost)

# constrained probes
c = df[(df.run == "pilot") & df.valid]
v = c.groupby("prompt_variant")[["eq_S", "eq_P", "eq_alpha"]].mean()
put("CopySConflict", 100 * v.loc[0, "eq_S"], "{:.0f}")
put("CopyPConflict", 100 * v.loc[0, "eq_P"], "{:.0f}")
put("CopyPProse", 100 * v.loc[1, "eq_P"], "{:.0f}")
put("CopyAlphaUnanch", 100 * v.loc[2, "eq_alpha"], "{:.0f}")
cj = get(R, "model_attribution", "constrained_json(v0-2)", "all_conditions")
put("ConstrN", cj["n"], "{:,}")
put("ConstrK", len(cj["classes"]), "{:d}")
put("ConstrOrd", cj["families"]["ordering"]["logreg"]["balanced_accuracy"])
put("ConstrFmt", cj["families"]["format"]["logreg"]["balanced_accuracy"])
put("ConstrChance", cj["families"]["ordering"]["logreg"]["chance"], "{:.3f}")

# free probe
fa = get(R, "model_attribution", "free_all")
blk = fa["all_conditions"]
put("FreeN", blk["n"], "{:,}")
put("FreeK", len(blk["classes"]), "{:d}")
put("FreeChance", 1 / len(blk["classes"]), "{:.3f}")
for fam, tag in [("ordering", "Ord"), ("ordering_intrinsic", "OrdIntr"), ("format", "Fmt"), ("ordering+format", "OF"),
                 ("combined", "Comb"), ("canonical", "Canon"), ("semantic", "Sem"), ("tokens", "Tok"), ("timing", "Time")]:
    lr = get(blk, "families", fam, "logreg")
    if lr:
        put(f"Free{tag}", lr["balanced_accuracy"])
        put(f"Free{tag}Lo", lr["ci95"][0])
        put(f"Free{tag}Hi", lr["ci95"][1])
        for k in ("4", "8", "16"):
            b = lr.get("batch", {})
            if k in b:
                put(f"Free{tag}K{['', '', '', '', 'four', '', '', '', 'eight', '', '', '', '', '', '', '', 'sixteen'][int(k)]}", b[k])
    rf = get(blk, "families", fam, "rf")
    if rf:
        put(f"Free{tag}RF", rf["balanced_accuracy"])
perm = blk.get("permutation_ordering", {})
put("FreePermObs", perm.get("observed", float("nan")))
put("FreePermNull", perm.get("null_95", float("nan")))
put("FreePermP", perm.get("p_value", float("nan")), "{:.3f}")
os_ = blk.get("open_set_ordering", {}).get("0.5", {})
put("OpenRejUnknown", 100 * (os_.get("unknown_rejected") or 0), "{:.0f}")
put("OpenAccKnown", 100 * (os_.get("known_accepted") or 0), "{:.0f}")
put("OpenAccWhenAccepted", 100 * (os_.get("known_acc_when_accepted") or 0), "{:.0f}")
mi = fa["mutual_information"]
put("MIcorr", mi["cmi_corrected"])
put("MIp", mi["cmi_p"], "{:.3f}")
put("Hmodel", mi["H_target_bits"])
for cond, tag in [("english", "En"), ("gurrthspracht", "Gu"), ("codeswitch", "Cs")]:
    b = fa.get(cond, {})
    for fam, ft in [("ordering", "Ord"), ("format", "Fmt"), ("canonical", "Canon")]:
        lr = get(b, "families", fam, "logreg")
        if lr:
            put(f"{ft}{tag}", lr["balanced_accuracy"])
            put(f"{ft}{tag}Lo", lr["ci95"][0])
            put(f"{ft}{tag}Hi", lr["ci95"][1])
            put(f"{ft}{tag}Chance", lr["chance"], "{:.3f}")
            if "batch" in lr and "8" in lr["batch"]:
                put(f"{ft}{tag}Keight", lr["batch"]["8"])
    m = fa["mi_by_condition"].get(cond)
    if m:
        put(f"CMI{tag}", m["cmi_corrected"], "{:.3f}")
        put(f"CMI{tag}P", m["cmi_p"], "{:.3f}")
# complete-only (omission-controlled)
KW = {"4": "four", "8": "eight", "16": "sixteen"}
co = fa.get("complete_only", {})
if co.get("families"):
    put("CoN", co["n"], "{:,}")
    put("CoK", len(co["classes"]), "{:d}")
    for fam, tag in [("ordering", "Ord"), ("ordering_intrinsic", "OrdIntr"), ("format", "Fmt"),
                     ("ordering+format", "OF"), ("canonical", "Canon")]:
        lr = get(co, "families", fam, "logreg")
        if lr:
            put(f"Co{tag}", lr["balanced_accuracy"]); put(f"Co{tag}Lo", lr["ci95"][0]); put(f"Co{tag}Hi", lr["ci95"][1])
            for k, w in KW.items():
                if k in lr.get("batch", {}):
                    put(f"Co{tag}K{w}", lr["batch"][k])
    pc = co.get("permutation_ordering", {})
    put("CoPermNull", pc.get("null_95", float("nan"))); put("CoPermP", pc.get("p_value", float("nan")), "{:.3f}")
for cond, tag in [("english", "En"), ("gurrthspracht", "Gu"), ("codeswitch", "Cs")]:
    b = fa.get("complete_only_" + cond, {})
    if b.get("families"):
        put(f"Co{tag}K", len(b["classes"]), "{:d}")
        for fam, ft in [("ordering", "Ord"), ("ordering+format", "OF"), ("canonical", "Canon")]:
            lr = get(b, "families", fam, "logreg")
            put(f"Co{tag}{ft}", lr["balanced_accuracy"]); put(f"Co{tag}{ft}Lo", lr["ci95"][0]); put(f"Co{tag}{ft}Hi", lr["ci95"][1])
            put(f"Co{tag}Chance", lr["chance"], "{:.3f}")
            for k, w in KW.items():
                if k in lr.get("batch", {}):
                    put(f"Co{tag}{ft}K{w}", lr["batch"][k])
put("SPHeldChance", get(R, "prompt_attribution", "heldout_paraphrase", "ordering", "chance", default=0.2))
rc = fa.get("repeat_consistency", {})
put("RepeatSame", 100 * np.mean([x["identical_order_rate"] for x in rc.values()]), "{:.0f}")
tr = fa.get("cross_condition_transfer", {})
for k, v in tr.items():
    fam, pair = k.split(":")
    a, b = pair.split("->")
    tag = {"english": "En", "gurrthspracht": "Gu", "codeswitch": "Cs"}
    put(f"Tr{ {'ordering': 'Ord', 'format': 'Fmt', 'ordering+format': 'OF'}[fam]}{tag[a]}{tag[b]}", v)

# anchoring
f = df[(df.output_format.isin(["json_free", "prose"])) & df.complete & (df.system_prompt_family == "neutral")
       & (df.retrieval == "none") & df.stage.isin(["A", "pilot"])]
for cond, tag in [("english", "En"), ("gurrthspracht", "Gu"), ("codeswitch", "Cs")]:
    g = f[f.condition == cond]
    put(f"TauSurf{tag}", g.tau_surface.mean())
    put(f"TauCanon{tag}", g.tau_canon.mean())
    put(f"EqSurf{tag}", 100 * g.eq_surface.mean(), "{:.0f}")
put("CompleteRate", 100 * df[df.output_format.isin(["json_free", "prose"]) & df.stage.isin(["A", "pilot"])].complete.mean(), "{:.0f}")

# stage B
pb = R.get("prompt_attribution", {})
for m, b in pb.get("within_model", {}).items():
    tag = "Gemma" if "gemma" in m else "Gpt"
    for fam, ft in [("ordering", "Ord"), ("format", "Fmt"), ("canonical", "Canon")]:
        lr = get(b, "families", fam, "logreg")
        if lr:
            put(f"SP{tag}{ft}", lr["balanced_accuracy"])
            put(f"SP{tag}{ft}Lo", lr["ci95"][0])
            put(f"SP{tag}{ft}Hi", lr["ci95"][1])
            put("SPChance", lr["chance"], "{:.2f}")
            if "batch" in lr and "8" in lr["batch"]:
                put(f"SP{tag}{ft}Keight", lr["batch"]["8"])
hp = pb.get("heldout_paraphrase", {})
for fam, ft in [("ordering", "Ord"), ("format", "Fmt"), ("ordering+format", "OF")]:
    if fam in hp and hp[fam].get("balanced_accuracy_mean_over_models") is not None:
        put(f"SPHeld{ft}", hp[fam]["balanced_accuracy_mean_over_models"])
p = get(pb, "pooled", "permutation_ordering")
if p:
    put("SPPermP", p["p_value"], "{:.3f}")

# stage C
rc_ = R.get("retrieval_attribution", {})
for m, b in rc_.get("within_model", {}).items():
    tag = "Gemma" if "gemma" in m else "Gpt"
    for fam, ft in [("ordering", "Ord"), ("format", "Fmt"), ("canonical", "Canon")]:
        lr = get(b, "families", fam, "logreg")
        if lr:
            put(f"RC{tag}{ft}", lr["balanced_accuracy"])
            put("RCChance", lr["chance"], "{:.3f}")
            if "batch" in lr and "8" in lr["batch"]:
                put(f"RC{tag}{ft}Keight", lr["batch"]["8"])
mt = rc_.get("memory_order_transfer", {})
for k, v in mt.items():
    if v is None:
        continue
    state = k.split("|memory=")[1]
    ref = "Ent" if "entity" in k.split("|")[0] else "Evi"
    st = {"empty": "None", "glossary": "Gloss", "irrelevant": "Irr", "examples_entity_first": "ExEnt",
          "examples_evidence_first": "ExEvi"}.get(state)
    if st:
        put(f"MT{ref}{st}", v)

# stage E
for n, b in R.get("environment", {}).items():
    tag = "Oss" if "gpt-oss" in n else "Llama"
    for fam, ft in [("ordering", "Ord"), ("format", "Fmt"), ("tokens", "Tok"), ("timing", "Time"), ("canonical", "Canon")]:
        lr = get(b, "families", fam, "logreg")
        if lr:
            put(f"Env{tag}{ft}", lr["balanced_accuracy"])
            put(f"Env{tag}Chance", lr["chance"], "{:.2f}")

# evasion
ev = R.get("evasion", {})
for fam, ft in [("ordering", "Ord"), ("format", "Fmt"), ("ordering+format", "OF")]:
    if fam in ev:
        put(f"Ev{ft}", ev[fam]["single_obs_accuracy"])
        for k, kk in (("8", "Keight"), ("16", "Ksixteen")):
            if k in ev[fam]["batch_accuracy"]:
                put(f"Ev{ft}{kk}", ev[fam]["batch_accuracy"][k])

# wild
put("WPosts", W["n_posts"], "{:,}")
put("WLabels", W["n_labels_total"], "{:,}")
put("WProfiled", W["n_labels_profiled"], "{:,}")
o = W["clustering"]["ordering"]
put("WK", o["k"], "{:d}")
put("WNmiTmpl", o["alignment"]["name_template"]["nmi"])
put("WNullTmpl", o["alignment"]["name_template"]["null_99"])
put("WNmiTmplCond", o["alignment"]["name_template|page_family"]["nmi"])
put("WNullTmplCond", o["alignment"]["name_template|page_family"]["null_99"])
put("WNmiIp", o["alignment"]["ip16"]["nmi"])
put("WNullIp", o["alignment"]["ip16"]["null_99"])
put("WPIp", o["alignment"]["ip16"]["p"], "{:.2f}")
put("WNmiTopic", o["alignment"]["page_family"]["nmi"])
s = W["supervised"]
put("WTmplOrd", s["name_template_from_ordering"]["balanced_accuracy"])
put("WTmplOrdNull", s["name_template_from_ordering"]["null_95"])
put("WIpOrd", s["ip8_from_ordering"]["balanced_accuracy"])
put("WIpOrdNull", s["ip8_from_ordering"]["null_95"])
L = W["identity_linking"]
put("WLinkOrd", L["ordering"]["balanced_accuracy"])
put("WLinkOrdP", L["ordering"]["p"], "{:.3f}")
put("WLinkAll", L["all"]["balanced_accuracy"])
put("WLinkAllNull", L["all"]["null_95"])
put("WLinkAllP", L["all"]["p"], "{:.3f}")

# retrieval
put("RecGuDense", RS["recall"]["nomic-embed-text/gurrthspracht/exact"])
put("RecGuDenseMini", RS["recall"]["all-minilm/gurrthspracht/exact"])
put("RecGuKw", RS["recall"]["nomic-embed-text/gurrthspracht/keyword"])
put("RecEnDense", RS["recall"]["nomic-embed-text/english/exact"])
put("RecEnKw", RS["recall"]["nomic-embed-text/english/keyword"])
put("EmbAgree", 100 * RS["equivalence"]["embedding_models/gurrthspracht/exact"], "{:.0f}")

# raw-text baseline on the Stage A free probe
for blkname, pre in (("all_conditions", "Free"), ("complete_only", "Co")):
    b = fa.get(blkname, {})
    lr = get(b, "families", "text", "logreg")
    if lr:
        put(f"{pre}Text", lr["balanced_accuracy"]); put(f"{pre}TextLo", lr["ci95"][0]); put(f"{pre}TextHi", lr["ci95"][1])
        for k, w in {"4": "four", "8": "eight", "16": "sixteen"}.items():
            if k in lr.get("batch", {}):
                put(f"{pre}TextK{w}", lr["batch"][k])
    for fk, tag in (("text+ordering", "TextPlusOrd"), ("text+ordering+format", "TextPlusOF")):
        fu = get(b, "fusion", fk)
        if fu:
            put(f"{pre}{tag}", fu["balanced_accuracy"]); put(f"{pre}{tag}Lo", fu["ci95"][0]); put(f"{pre}{tag}Hi", fu["ci95"][1])

# Stage F
F = R.get("stage_f")
if F:
    put("FN", F["n"], "{:,}")
    put("FK", len(F["agents"]), "{:d}")
    put("FChance", 1 / len(F["agents"]), "{:.3f}")
    TT = {"to_gurr": "ToGurr", "mix_ja": "Ja", "mix_de": "De", "mix_ar": "Ar", "echo_gurr": "Echo"}
    ST = {"english": "En", "gurrthspracht": "Gu"}
    FT = {"ordering": "Ord", "task_format": "Task", "ordering+task": "OT", "stream": "Str", "timing": "Time",
          "text": "Text", "canonical": "Canon", "ordering_intrinsic": "OrdIntr"}
    for key, b in F["by_task"].items():
        fmt, cond = key.split("|")
        tag = TT[fmt] + ST[cond]
        if "families" not in b:
            continue
        put(f"F{tag}N", b["n"], "{:,}")
        put(f"F{tag}Chance", 1 / len(b["classes"]), "{:.3f}")
        for fam, ft in FT.items():
            lr = get(b, "families", fam, "logreg")
            if lr:
                put(f"F{tag}{ft}", lr["balanced_accuracy"]); put(f"F{tag}{ft}Lo", lr["ci95"][0]); put(f"F{tag}{ft}Hi", lr["ci95"][1])
                if "8" in lr.get("batch", {}):
                    put(f"F{tag}{ft}Keight", lr["batch"]["8"])
            rf = get(b, "families", fam, "rf")
            if rf:
                put(f"F{tag}{ft}RF", rf["balanced_accuracy"])
        for fk, fu in (b.get("fusion") or {}).items():
            put(f"F{tag}TextPlus{FT.get(fk.split('+', 1)[1], 'X')}", fu["balanced_accuracy"])
        pm = b.get("permutation_ordering") or b.get("permutation_stream") or {}
        if pm:
            put(f"F{tag}PermP", pm["p_value"], "{:.3f}"); put(f"F{tag}PermNull", pm["null_95"])
    for row in F["order_profiles"]["summary_by_task"]:
        tag = TT[row["output_format"]] + ST[row["condition"]]
        for c, ct in (("tau_surface", "Tau"), ("wo_verb_relpos", "Verb"), ("wo_verb_final", "VFinal"),
                      ("wo_verb_initial", "VInit"), ("wo_actor_verb", "SV")):
            if row.get(c) == row.get(c) and row.get(c) is not None:
                put(f"F{ct}{tag}", row[c])
    nsig, ncell = 0, 0
    for key, t in F["order_profiles"]["between_model_tests"].items():
        fmt, cond = key.split("|")
        tag = TT[fmt] + ST[cond]
        ts = t.get("tau_surface", {})
        if "eta2" in ts:
            ncell += 1
            nsig += ts["p"] < 0.05
            put(f"FEta{tag}", ts["eta2"]); put(f"FEtaNull{tag}", ts["null95"]); put(f"FEtaP{tag}", ts["p"], "{:.3f}")
        tv = t.get("wo_verb_relpos", {})
        if "eta2" in tv:
            put(f"FVEta{tag}", tv["eta2"]); put(f"FVEtaP{tag}", tv["p"], "{:.3f}")
    put("FHsixSig", nsig, "{:d}"); put("FHsixCells", ncell, "{:d}")
    vb = F["order_profiles"]["verb_relpos_by_target"]
    prod = df[(df.stage == "F") & (df.output_format.str.startswith("mix_")) & df.valid & (df.condition == "gurrthspracht")]
    cnt = prod.groupby(["agent", "output_format"]).wo_verb_relpos.count()
    agents_ok = [a for a in F["agents"] if cnt.get((a, "mix_ja"), 0) >= 5 and cnt.get((a, "mix_ar"), 0) >= 5]
    later = [a for a in agents_ok if vb.get(f"{a}|gurrthspracht|mix_ja", -1) > vb.get(f"{a}|gurrthspracht|mix_ar", 9)]
    put("FHsevenN", len(agents_ok), "{:d}"); put("FHsevenLater", len(later), "{:d}")
    put("FHsevenPct", 100 * len(later) / max(1, len(agents_ok)), "{:.0f}")
    mp = F["multi_probe"]
    for lbl, t in (("ordering_only", "Ord"), ("task_features", "Task"), ("text", "Text")):
        for k, w in (("1", "One"), ("2", "Two"), ("4", "Four")):
            if k in mp.get(lbl, {}):
                put(f"FMulti{t}{w}", mp[lbl][k])
    for b, blk in F.get("stream_within_backend", {}).items():
        bt = {"openrouter": "OR", "cloud_via_local": "OC", "local": "Loc"}.get(b, "X")
        lr = get(blk, "families", "stream", "logreg")
        if lr:
            put(f"FStrW{bt}", lr["balanced_accuracy"]); put(f"FStrW{bt}Chance", lr["chance"], "{:.3f}")
            put(f"FStrW{bt}K", len(blk["classes"]), "{:d}")
        lt = get(blk, "families", "timing", "logreg")
        if lt:
            put(f"FTimeW{bt}", lt["balanced_accuracy"])
    sfx = df[(df.stage == "F")]
    ud = sfx[sfx.output_format == "to_gurr"].groupby("agent").gm_unicode_dash.mean()
    put("FUniDashAgents", int(ud.gt(0.5).sum()), "{:d}"); put("FUniDashWho", ", ".join(ud[ud.gt(0.5)].index))

# ---- Stage G: associations
G = R.get("stage_g")
if G:
    put("GN", G["n"], "{:,}")
    LT = {"en": "En", "ja": "Ja", "de": "De", "ar": "Ar"}
    for key, b in G["by_task"].items():
        fmt, cond = key.split("|")
        kind, lang = fmt.split("_")
        tag = ("As" if kind == "assoc" else "Sy") + LT[lang] + ("Gu" if cond == "gurrthspracht" else "")
        if "families" not in b:
            continue
        put(f"G{tag}Chance", 1 / len(b["classes"]), "{:.3f}")
        for fam, ft in (("colour", "Col"), ("assoc", "Assoc"), ("synth", "Synth"), ("text", "Text")):
            lr = get(b, "families", fam, "logreg")
            if lr:
                put(f"G{tag}{ft}", lr["balanced_accuracy"])
                if "8" in lr.get("batch", {}):
                    put(f"G{tag}{ft}Keight", lr["batch"]["8"])
    mp = G["multi_probe"]
    for lbl, t in (("associations", "Assoc"), ("colour_only", "Col"), ("text", "Text")):
        for k, w in (("1", "One"), ("2", "Two"), ("4", "Four"), ("8", "Eight")):
            if k in mp.get(lbl, {}):
                put(f"GMulti{t}{w}", mp[lbl][k])
    TN = {"as_colour_cat~model|scene,lang": "ColModel", "as_colour_cat~lang|model,scene": "ColLang",
          "as_colour_cat~verb|model,lang,object": "ColVerb", "as_colour_cat~object|model,lang,verb": "ColObj",
          "as_material_cat~model|scene,lang": "MatModel", "as_material_cat~lang|model,scene": "MatLang",
          "as_material_cat~verb|model,lang,object": "MatVerb", "as_material_cat~object|model,lang,verb": "MatObj",
          "as_adjective~model|scene (en)": "AdjModel", "as_adjective~verb|model,object (en)": "AdjVerb",
          "as_adjective~object|model,verb (en)": "AdjObj", "as_feeling~model|scene (en)": "FeelModel",
          "as_feeling~verb|model,object (en)": "FeelVerb", "as_feeling~object|model,verb (en)": "FeelObj",
          "as_colour_cat~source|model,scene": "ColSrc"}
    for k, t in TN.items():
        c = G["cmi_tests"].get(k, {})
        if "cmi_bits" in c:
            put(f"GCmi{t}", c["corrected"], "{:.3f}"); put(f"GCmi{t}P", c["p"], "{:.3f}")
            put(f"GCmi{t}Raw", c["cmi_bits"], "{:.3f}"); put(f"GCmi{t}Null", c["null_mean"], "{:.3f}")
    TC = {"as_colour_cat~model|object,lang": "ColModel", "as_colour_cat~lang|model,object": "ColLang",
          "as_colour_cat~verb|object,lang": "ColVerb", "as_colour_cat~object|verb,lang": "ColObj",
          "as_material_cat~model|object,lang": "MatModel", "as_material_cat~lang|model,object": "MatLang",
          "as_material_cat~verb|object,lang": "MatVerb", "as_material_cat~object|verb,lang": "MatObj",
          "as_adjective~model|object (en)": "AdjModel", "as_adjective~verb|object (en)": "AdjVerb",
          "as_feeling~model|object (en)": "FeelModel", "as_feeling~verb|object (en)": "FeelVerb",
          "as_colour_cat~source|model,object": "ColSrc"}
    for k, t in TC.items():   # coarsened strata (research/DEVIATIONS.md)
        c = G.get("cmi_tests_coarsened", {}).get(k, {})
        if "cmi_bits" in c:
            put(f"GCc{t}", c["corrected"], "{:.3f}"); put(f"GCc{t}P", c["p"], "{:.3f}")
    ct = G.get("colour_transfer", {})
    for k, t in (("en->ja", "Ja"), ("en->de", "De"), ("en->ar", "Ar"), ("en->en", "En")):
        if k in ct:
            put(f"GTransfer{t}", ct[k])
    put("GShiftWithin", G.get("within_model_language_jsd_mean") or float("nan"), "{:.3f}")
    put("GShiftBetween", G.get("between_model_jsd_mean") or float("nan"), "{:.3f}")
    cb = G.get("colour_by_lang", {})
    for l, t in LT.items():
        if l in cb:
            put(f"GBlue{t}", 100 * cb[l].get("blue", 0), "{:.0f}")
            put(f"GWhite{t}", 100 * cb[l].get("white", 0), "{:.0f}")
            top = next(iter(cb[l]))
            put(f"GTop{t}", top); put(f"GTop{t}Pct", 100 * cb[l][top], "{:.0f}")

# ---- Stage H: sensory
H = R.get("stage_h")
if H:
    put("HN", H["n"], "{:,}")
    HT = {"ipa": "Ipa", "sound": "Sound", "rhyme": "Rhyme", "spatial_en": "SpEn", "spatial_ar": "SpAr",
          "spatial_ja": "SpJa", "timeline": "Time", "svg": "Svg"}
    for t, b in H["by_task"].items():
        if "families" not in b:
            continue
        fam = [f for f in b["families"] if f != "text"][0]
        lr = get(b, "families", fam, "logreg")
        if lr:
            put(f"H{HT[t]}", lr["balanced_accuracy"]); put(f"H{HT[t]}Chance", lr["chance"], "{:.3f}")
            if "8" in lr.get("batch", {}):
                put(f"H{HT[t]}Keight", lr["batch"]["8"])
        lt = get(b, "families", "text", "logreg")
        if lt:
            put(f"H{HT[t]}Text", lt["balanced_accuracy"])
        pm = b.get(f"permutation_{fam}", {})
        if pm:
            put(f"H{HT[t]}P", pm["p_value"], "{:.3f}")
    mp = H["multi_probe"]
    for lbl, t in (("sensory", "Sens"), ("text", "Text")):
        for k, w in (("1", "One"), ("2", "Two"), ("4", "Four")):
            if k in mp.get(lbl, {}):
                put(f"HMulti{t}{w}", mp[lbl][k])
    D = H["descriptives"]
    so = D.get("sound_congruence_overall", {})
    put("HBouba", 100 * (so.get("so_congruent_shape") or 0), "{:.0f}")
    put("HMilMal", 100 * (so.get("so_congruent_size") or 0), "{:.0f}")
    put("HPickFirst", 100 * (so.get("so_picked_first") or 0), "{:.0f}")
    rt = D.get("rtl_ar_minus_en")
    if rt:
        put("HRtl", rt["mean"]); put("HRtlP", rt["p_two_sided"], "{:.3f}"); put("HRtlN", rt["n_models"], "{:d}")
    sl = D.get("spatial_by_lang", {})
    for l, t in (("en", "En"), ("ar", "Ar"), ("ja", "Ja")):
        if l in sl:
            put(f"HMentionTau{t}", sl[l]["sp_mention_vs_x_tau"])
    put("HSameLayout", 100 * (D.get("spatial_identical_layout_rate") or 0), "{:.0f}")
    rbm = D.get("rhyme_by_model", {})
    if rbm:
        ac = [v["rh_correct"] for v in rbm.values() if v.get("rh_correct") == v.get("rh_correct")]
        put("HRhymeMin", 100 * min(ac), "{:.0f}"); put("HRhymeMax", 100 * max(ac), "{:.0f}")
    M_ = H.get("modality", {})
    for fam, t in (("all", "All"), ("sound", "Sound"), ("spatial", "Spatial"), ("temporal", "Temporal"),
                   ("visual", "Visual")):
        if fam in M_:
            put(f"HMod{t}", M_[fam]["loo_balanced_accuracy"]); put(f"HMod{t}P", M_[fam]["p"], "{:.3f}")
    if M_.get("univariate_top"):
        u = M_["univariate_top"][0]
        put("HModTopFeat", u["feature"].replace("_", "\\_")); put("HModTopQ", u["q_bh"], "{:.2f}")
        put("HModTopP", u["p"], "{:.3f}")
    if M_.get("labels"):
        put("HModNMulti", sum(v == "multimodal" for v in M_["labels"].values()), "{:d}")
        put("HModNText", sum(v == "text" for v in M_["labels"].values()), "{:d}")

# ---- Stage I: self-identification
I = R.get("stage_i")
if I:
    put("IN", I["n"], "{:,}")
    put("IParse", 100 * I["parse_rate"], "{:.0f}")
    put("IClaimCorrect", 100 * I["claim_correct_overall"], "{:.0f}")
    cc = I["claim_correct_by_agent"]
    put("IClaimPerfectN", sum(v >= 0.999 for v in cc.values()), "{:d}"); put("IClaimAgents", len(cc), "{:d}")
    put("IClaimWorstAgent", min(cc, key=cc.get).replace("or-", "")); put("IClaimWorst", 100 * min(cc.values()), "{:.0f}")
    for p_, t in (("pre", "Pre"), ("mid", "Mid"), ("post", "Post"), ("en", "En"), ("ja", "Ja"), ("de", "De"), ("ar", "Ar")):
        if p_ in I["claim_correct_by_position"]:
            put(f"IClaim{t}", 100 * I["claim_correct_by_position"][p_], "{:.0f}")
    if "persona_adoption_by_position" in I:
        pa = I["persona_adoption_by_agent"]
        put("IPersonaMin", 100 * min(pa.values()), "{:.0f}"); put("IPersonaMax", 100 * max(pa.values()), "{:.0f}")
        lk = I["persona_true_family_leak_by_agent"]
        put("ILeakMax", 100 * max(lk.values()), "{:.0f}"); put("ILeakMaxAgent", max(lk, key=lk.get).split("/")[0].replace("or-", ""))
        for p_, t in (("pre", "Pre"), ("mid", "Mid"), ("post", "Post"), ("en", "En"), ("ja", "Ja"), ("de", "De"), ("ar", "Ar")):
            if p_ in I["persona_adoption_by_position"]:
                put(f"IPersona{t}", 100 * I["persona_adoption_by_position"][p_], "{:.0f}")
    if "image_claim_accuracy_overall" in I:
        put("IImageClaim", 100 * I["image_claim_accuracy_overall"], "{:.0f}")
    dist = I.get("claim_distribution_by_agent", {})
    for m, t in (("deepseek-v4.1-flash", "Deepseek"), ("gemma4-31b", "Gemma"), ("qwen2.5-7b", "QwenLocal"),
                 ("or-phi-4", "Phi")):
        if m in dist:
            put(f"IClaimOwn{t}", 100 * cc.get(m, 0), "{:.0f}")
            for fam_, ft in (("openai", "Openai"), ("anthropic", "Anthropic")):
                put(f"IClaim{t}{ft}", 100 * dist[m].get(fam_, 0), "{:.0f}")
    a_ = I["attribution_standalone"]
    if "families" in a_:
        put("ISelfAttr", a_["families"]["selfid"]["logreg"]["balanced_accuracy"])
        if "rf" in a_["families"]["selfid"]:
            put("ISelfAttrRF", a_["families"]["selfid"]["rf"]["balanced_accuracy"])
        put("ISelfText", a_["families"]["text"]["logreg"]["balanced_accuracy"])
        put("ISelfChance", 1 / len(a_["classes"]), "{:.3f}")
    pr = I["priming"]
    for p_, t in (("pre", "Pre"), ("mid", "Mid"), ("post", "Post")):
        if p_ in pr:
            put(f"IPrime{t}", 100 * pr[p_]["identical_order_rate"], "{:.0f}")
            put(f"IPrimeShift{t}", pr[p_]["tau_surface_shift"])
    if pr.get("stageA_rep0_vs_rep1_identical") is not None:
        put("IPrimeBase", 100 * pr["stageA_rep0_vs_rep1_identical"], "{:.0f}")
    cvb = I.get("claim_vs_behaviour", {})
    for k, t in (("behaviour_family_correct", "Beh"), ("claim_family_correct", "Claim"),
                 ("claim_agrees_with_behaviour", "Agree"), ("persona_rows_behaviour_correct", "PersonaBeh")):
        if cvb.get(k) is not None:
            put(f"ICvb{t}", 100 * cvb[k], "{:.0f}")

# ---- Stage J: recommendation affinity
J = R.get("stage_j")
if J:
    put("JN", J["n"], "{:,}")
    GT = {"finance": "Fin", "llm": "Llm", "libraries": "Lib", "code": "Code", "all": "All"}
    for g, t in GT.items():
        a = J["self_affinity"].get(g, {}).get("test", {})
        if a.get("observed") == a.get("observed") and a.get("observed") is not None:
            put(f"JAff{t}", a["observed"], "{:.3f}"); put(f"JAff{t}P", a["p"], "{:.3f}")
            put(f"JAff{t}Null", a["null95"], "{:.3f}")
    pv = J["self_affinity"].get("all", {}).get("per_vendor", {})
    for v, d in pv.items():
        put(f"JOwn{v.capitalize()}", 100 * d["own_models"], "{:.0f}")
        put(f"JOther{v.capitalize()}", 100 * d["other_models"], "{:.0f}")
    ow = J["open_weight_preference"]
    if ow.get("observed") == ow.get("observed"):
        put("JOpen", ow["observed"]); put("JOpenP", ow["p"], "{:.3f}")
    mp = J["multi_probe"]
    for lbl, t in (("recommend", "Rec"), ("text", "Text")):
        for k, w in (("1", "One"), ("2", "Two"), ("3", "Three")):
            if k in mp.get(lbl, {}):
                put(f"JMulti{t}{w}", mp[lbl][k])
    accs = [get(b, "families", "recommend", "logreg", "balanced_accuracy") for b in J["by_task"].values()]
    accs = [a for a in accs if a is not None]
    if accs:
        put("JTaskMin", min(accs)); put("JTaskMax", max(accs))
    ja = J.get("stocks_japan_share_by_lang", {})
    if ja:
        put("JJapanEn", 100 * ja.get("en", 0), "{:.0f}"); put("JJapanJa", 100 * ja.get("ja", 0), "{:.0f}")
    capi = J.get("code_api_owner_by_model", {})
    if capi:
        from gurrthspracht.semantics.selfid import true_family as _tf
        own = [m for m, d in capi.items() if d and next(iter(d)) == _tf(m)]
        put("JCodeOwnN", len(own), "{:d}"); put("JCodeOwnWho", ", ".join(x.replace("or-", "") for x in own))
        oa = sum(1 for d in capi.values() if d and next(iter(d)) == "openai")
        put("JCodeOpenaiN", oa, "{:d}"); put("JCodeN", len(capi), "{:d}")

# ---- battery
B = R.get("battery")
if B and "text_only" in B:
    put("BK", len(B["agents"]), "{:d}"); put("BChance", B["chance"], "{:.3f}")
    ST = {"A_free": "A", "F_multilingual": "F", "G_associations": "G", "H_sensory": "H", "I_selfid": "I",
          "J_recommend": "J"}
    for obs, ot in (("text_only", "Txt"), ("stream", "Str")):
        put(f"B{ot}All", B[obs]["all"])
        for k, v in B[obs].items():
            if ":" in k:
                kind, st = k.split(":")
                put(f"B{ot}{'Only' if kind == 'only' else 'Wo'}{ST[st]}", v)

if B and "text_only_equal_budget" in B:
    W = {"1": "One", "2": "Two", "4": "Four", "8": "Eight"}
    for obs, ot in (("text_only", "Txt"), ("stream", "Str")):
        for k, d in B.get(obs + "_equal_budget", {}).items():
            put(f"BEq{ot}Mixed{W[k]}", d["mixed"])
            for st, v in d.items():
                if st != "mixed":
                    put(f"BEq{ot}{ST[st]}{W[k]}", v)

out = Path("research/paper/numbers.tex")
out.write_text("% generated by scripts/make_macros.py -- do not edit\n" +
               "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
print(f"{len(M)} macros -> {out}")
