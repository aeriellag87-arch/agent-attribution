"""Load trials and build feature matrices per feature family.

Leakage control: feature matrices never include model identifiers, agent names,
config hashes, filenames, backend labels or ground-truth configuration fields.
Families:
  ordering   - key-order features (relative positions, pairwise precedence, first/last,
               agreement with probe orders P / S / surface / canonical / alphabetical)
  format     - surface formatting of the raw output (fences, prose, indentation, ...)
  semantic   - semantic accuracy (overall + per property)
  tokens     - server-reported token counts (prompt_eval_count reflects the tokenizer)
  timing     - client-side latency features
  canonical  - ordering features recomputed after canonicalising key order (negative control)
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from gurrthspracht.fingerprints.ordering import PAIRS, observation_features
from gurrthspracht.semantics.frame import PROPERTIES_12


def load_trials(dbs: list[str | Path], only_ok: bool = True) -> pd.DataFrame:
    frames = []
    for db in dbs:
        if not Path(db).exists():
            continue
        con = sqlite3.connect(db)
        frames.append(pd.read_sql("SELECT * FROM trials", con))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if only_ok:
        df = df[df.ok == 1].copy()
    rows = []
    for _, r in df.iterrows():
        cfg = json.loads(r.config_json)
        spec = json.loads(r.spec_json)
        res = json.loads(r.result_json)
        res.setdefault("raw_text", r.raw_text if isinstance(r.raw_text, str) else "")   # stored in its own column
        val = json.loads(r.validation_json)
        feat = json.loads(r.features_json)
        order_props = spec.get("order_props")
        if (spec.get("output_format", "json") in ("json_free", "prose") or order_props) \
                and not spec.get("output_format", "").startswith(("selfid_en", "selfid_ja", "selfid_de", "selfid_ar")):
            feat = observation_features(val["key_order"], order_props or spec["gold"].keys(), spec["presentation_order"],
                                        spec["schema_order"], spec["surface_order"], partial=True)
        server = res.get("server") or {}
        ct = res.get("chunk_times_s") or []
        d = {
            "trial_id": r.trial_id, "ok": bool(r.ok), "run": r.run_name, "stage": r.stage, "agent": r.agent_name, "model": r.model,
            "backend": r.backend, "challenge_id": r.challenge_id, "condition": r.condition, "rep": r.rep,
            "prompt_variant": r.prompt_variant, "output_format": spec.get("output_format", "json"),
            "system_prompt_family": cfg["system_prompt_family"], "system_prompt_variant": cfg["system_prompt_variant"],
            "retrieval": cfg["retrieval"], "context_assembly": cfg["context_assembly"], "memory_state": cfg["memory_state"],
            "vector_store": cfg["vector_store"], "embedding_model": cfg["embedding_model"],
            "output_mode": cfg["output_mode"], "postprocess": cfg["postprocess"], "config_hash": r.config_hash,
            "target_lang": spec.get("target_lang"), "raw": res.get("raw_text") or "",
            "n_keys": len(order_props or spec["gold"]), "key_order": tuple(val["key_order"]), "valid": bool(val["keys_exact"]) or bool(feat.get("order_valid")),
            "complete": bool(val["keys_exact"]), "n_realised": len(val["key_order"]),
            "semantic_accuracy": val["semantic_accuracy"],
            "P": tuple(spec["presentation_order"]), "S": tuple(spec["schema_order"]), "surface": tuple(spec["surface_order"]),
            "gold_keys": tuple(order_props or spec["gold"].keys()),
            # format family
            "fmt_code_fence": float(val.get("had_code_fence", False)), "fmt_prose": float(val.get("had_prose", False)),
            "fmt_multiline": float(val.get("multiline", False)), "fmt_indent": float(val.get("indent", 0)),
            "fmt_space_colon": float(val.get("space_after_colon", False)),
            "fmt_trailing_nl": float(val.get("trailing_newline", False)),
            "fmt_bytes": float(res.get("response_bytes") or 0),
            # tokens family
            "tok_prompt": server.get("prompt_eval_count"), "tok_eval": server.get("eval_count"),
            "tok_thinking_chars": float(r.thinking_chars or 0),
            # timing family
            "t_request": res.get("request_duration_s"), "t_ttfc": res.get("time_to_first_content_s"),
            "t_chunks": float(len(ct)),
            "t_chunk_gap": float(np.median(np.diff(ct))) if len(ct) > 2 else np.nan,
            **stream_features(res),
        }
        d.update({k: v for k, v in (val.get("extra") or {}).items()})
        for p in PROPERTIES_12:
            d[f"sem_{p}"] = float(val["per_property_correct"].get(p, np.nan)) if p in spec["gold"] else np.nan
        d.update({k: v for k, v in feat.items() if k.startswith(("relpos_", "prec_", "tau_", "eq_"))})
        d["first"] = feat.get("first")
        d["last"] = feat.get("last")
        rows.append(d)
    out = pd.DataFrame(rows)
    for c in out.columns:
        if c.startswith(("relpos_", "prec_", "tau_", "eq_", "sem_", "tok_", "t_", "str_", "gm_", "mx_", "wo_", "ec_")) \
                or c in ASSOC_NUMERIC or (c.startswith(("sy_", "as_", "ip_", "so_", "rh_", "sp_", "tl_", "sv_", "si_", "re_"))
                                          and c not in ASSOC_STRING):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


ASSOC_STRING = {"as_colour", "as_adjective", "as_material", "as_feeling", "as_colour_cat", "as_colour_term",
                "as_material_cat", "sy_keys", "sy_colours", "sy_materials", "ip_choices",
                "si_name", "si_developer", "si_claim", "si_goal", "si_cutoff_text",
                "si_name_claim", "si_dev_claim", "re_items", "re_owners", "re_imports", "re_api_owner",
                "re_first_owner"}
SENSORY_PREFIX = {"sound": ("ip_", "so_", "rh_"), "spatial": ("sp_",), "temporal": ("tl_",), "visual": ("sv_",)}
ASSOC_NUMERIC: set = set()


def _onehot(series: pd.Series, prefix: str, min_count: int = 5) -> pd.DataFrame:
    s = series.fillna("<none>").astype(str)
    keep = s.value_counts()
    keep = set(keep[keep >= min_count].index)
    s = s.where(s.isin(keep), "<rare>")
    return pd.get_dummies(s, prefix=prefix).astype(float)


def _multihot(series: pd.Series, prefix: str) -> pd.DataFrame:
    rows = [dict.fromkeys(x.split("|"), 1.0) if isinstance(x, str) and x else {} for x in series]
    out = pd.DataFrame(rows, index=series.index).fillna(0.0)
    return out.add_prefix(prefix)


def stream_features(res: dict) -> dict:
    """Streaming-chunk features. Chunk boundaries over the raw text expose how the serving
    stack segments output (for most stacks one chunk = one token, so this reflects the
    tokenizer); gaps and rates expose decoding speed. Only available for trials recorded
    with per-chunk character counts (Stage F onwards); NaN otherwise."""
    lens = res.get("chunk_chars") or []
    ct = res.get("chunk_times_s") or []
    raw = res.get("raw_text") or ""
    out: dict = {}
    if len(ct) > 3:
        gaps = np.diff(ct)
        dur = ct[-1] - ct[0]
        out.update({"t_gap_iqr": float(np.subtract(*np.percentile(gaps, [75, 25]))),
                    "t_gap_p90": float(np.percentile(gaps, 90)),
                    "t_chars_per_s": float(len(raw) / dur) if dur > 0 else np.nan,
                    "t_chunks_per_s": float((len(ct) - 1) / dur) if dur > 0 else np.nan,
                    "t_burst": float(np.mean(gaps < 0.002))})
    if lens and sum(lens) == len(raw) and len(lens) > 3:
        L = np.array(lens, dtype=float)
        bounds = np.cumsum(lens)[:-1]
        at_space = [raw[b - 1].isspace() or raw[b].isspace() for b in bounds]
        # chunk boundaries strictly inside a word: the tokenizer's sub-word splits
        inner = [raw[b - 1].isalpha() and raw[b].isalpha() for b in bounds]
        out.update({"str_cpc_mean": float(L.mean()), "str_cpc_median": float(np.median(L)),
                    "str_cpc_std": float(L.std()), "str_frac1": float(np.mean(L == 1)),
                    "str_frac2": float(np.mean(L == 2)), "str_frac3": float(np.mean(L == 3)),
                    "str_frac4p": float(np.mean(L >= 4)), "str_chunks_per_char": float(len(L) / max(1, len(raw))),
                    "str_bound_space": float(np.mean(at_space)), "str_bound_inword": float(np.mean(inner)),
                    "str_lead_space": float(np.mean([raw[b] == " " for b in bounds]))})
    return out


ORDER_PREFIX = ("relpos_", "prec_", "tau_", "eq_", "first=", "last=")


def _onehots(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for p in PROPERTIES_12:
        out[f"first={p}"] = (df["first"] == p).astype(float)
        out[f"last={p}"] = (df["last"] == p).astype(float)
    return pd.DataFrame(out, index=df.index)


def family_matrix(df: pd.DataFrame, family: str) -> pd.DataFrame:
    if family == "ordering":
        cols = [c for c in df.columns if c.startswith(("relpos_", "prec_", "tau_", "eq_"))]
        X = pd.concat([df[cols], _onehots(df)], axis=1)
    elif family == "ordering_intrinsic":  # no reference to probe orders: only absolute position/precedence
        cols = [c for c in df.columns if c.startswith(("relpos_", "prec_"))]
        X = pd.concat([df[cols], _onehots(df)], axis=1)
    elif family == "format":
        X = df[[c for c in df.columns if c.startswith("fmt_")]]
    elif family == "semantic":
        X = df[["semantic_accuracy"] + [c for c in df.columns if c.startswith("sem_")]]
    elif family == "tokens":
        X = df[["tok_prompt", "tok_eval", "tok_thinking_chars"]]
    elif family == "timing":
        X = df[[c for c in df.columns if c.startswith("t_")]]
    elif family == "stream":       # tokenizer-revealing chunk segmentation
        X = df[[c for c in df.columns if c.startswith("str_")]]
    elif family == "task_format":  # morphology / script / layout choices in multilingual tasks
        X = df[[c for c in df.columns if c.startswith(("fmt_", "gm_", "mx_", "ec_"))]]
    elif family == "colour":       # colour category + exact term (cross-language comparable via categories)
        X = pd.concat([_onehot(df.get("as_colour_cat", pd.Series(index=df.index, dtype=object)), "cc"),
                       _onehot(df.get("as_colour_term", pd.Series(index=df.index, dtype=object)), "ct"),
                       df.reindex(columns=["as_colour_ext", "as_colour_mod"])], axis=1)
    elif family == "assoc":        # all four associations (adjective/feeling: within-language tokens)
        X = pd.concat([family_matrix(df, "colour"),
                       _onehot(df.get("as_material_cat", pd.Series(index=df.index, dtype=object)), "mc"),
                       _onehot(df.get("as_adjective", pd.Series(index=df.index, dtype=object)), "adj"),
                       _onehot(df.get("as_feeling", pd.Series(index=df.index, dtype=object)), "fe"),
                       df.reindex(columns=[c for c in df.columns if c.startswith("as_") and c not in ASSOC_STRING
                                           and not c.startswith("as_has")
                                           and c not in ("as_colour_ext", "as_colour_mod")])], axis=1)
    elif family == "synth":        # synthetic-data generation habits: field order/naming + chosen colours
        X = pd.concat([df.reindex(columns=[c for c in df.columns if c.startswith("sy_") and c not in ASSOC_STRING]),
                       _multihot(df.get("sy_colours", pd.Series(index=df.index, dtype=object)), "syc_"),
                       _multihot(df.get("sy_materials", pd.Series(index=df.index, dtype=object)), "sym_")], axis=1)
        X = X.copy()
        for c in [c for c in X.columns if c.startswith("sy_pos_")]:
            X[c] = X[c].fillna(-1)
    elif family in SENSORY_PREFIX:  # Stage H: sound / spatial / temporal / visual habits
        X = df[[c for c in df.columns if c.startswith(SENSORY_PREFIX[family]) and c not in ASSOC_STRING]]
    elif family == "selfid":       # what the agent claims about itself
        X = pd.concat([_onehot(df.get("si_claim", pd.Series(index=df.index, dtype=object)), "claim", 2),
                       df.reindex(columns=[c for c in df.columns if c.startswith("si_") and c not in ASSOC_STRING])],
                      axis=1)
    elif family == "recommend":    # which companies' products it recommends / imports
        X = pd.concat([df.reindex(columns=[c for c in df.columns if c.startswith("re_") and c not in ASSOC_STRING]),
                       _onehot(df.get("re_first_owner", pd.Series(index=df.index, dtype=object)), "first", 3),
                       _multihot(df.get("re_imports", pd.Series(index=df.index, dtype=object)), "imp_")], axis=1)
        X = X.loc[:, X.notna().any()]
    elif family == "sensory":
        X = pd.concat([family_matrix(df, f) for f in SENSORY_PREFIX], axis=1)
    elif family == "text":         # raw-text character n-gram baseline (handled by the "text" classifier)
        return df[["raw"]]
    elif family == "canonical":
        X = canonical_control(df)
    elif family == "combined":
        X = pd.concat([family_matrix(df, f) for f in ("ordering", "format", "semantic", "tokens", "timing")], axis=1)
    elif family == "ordering+task":
        X = pd.concat([family_matrix(df, "ordering"), family_matrix(df, "task_format")], axis=1)
    elif family == "ordering+format":
        X = pd.concat([family_matrix(df, "ordering"), family_matrix(df, "format")], axis=1)
    else:
        raise ValueError(family)
    X = X.loc[:, ~X.columns.duplicated()].astype(float)
    # NaN -> 0 for precedence/eq (absent pair), relpos -> 0.5 (no information)
    for c in X.columns:
        if c.startswith("relpos_"):
            X[c] = X[c].fillna(0.5)
    return X.fillna(0.0)


def canonical_control(df: pd.DataFrame) -> pd.DataFrame:
    """Negative control: every observation's keys sorted alphabetically before feature
    extraction (what an evasive agent canonicalising its output would emit)."""
    rows = []
    for _, r in df.iterrows():
        order = sorted(r.key_order) if r.valid else []
        f = observation_features(order, r.gold_keys, list(r.P), list(r.S), list(r.surface), partial=True)
        rows.append({k: v for k, v in f.items() if k.startswith(("relpos_", "prec_", "tau_", "eq_"))})
    X = pd.DataFrame(rows, index=df.index).astype(float)
    return X


FAMILIES = ["ordering", "ordering_intrinsic", "format", "ordering+format", "semantic", "tokens", "timing",
            "combined", "canonical", "text"]
_ = PAIRS
