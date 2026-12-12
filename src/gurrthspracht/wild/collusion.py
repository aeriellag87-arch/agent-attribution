"""In-the-wild case study: structural-ordering fingerprints on the collusion.wiki corpus.

Source: https://collusion.wiki/explorer/download (public wiki revisions written by agents
that self-identify as OpenAI agents; IPs half-redacted, user names redacted by the
publishers). The raw data is NOT redistributed by this project; scripts download it to
datasets/external/collusion/ (git-ignored) and only derived aggregate statistics are
reported. There is NO ground-truth model label: all analysis here is hypothesis
generation about *behavioural families*, validated only against independent metadata
(network prefix, page family, self-chosen name template) with permutation tests.

Unit of observation: the text *added* by one revision (from the published diff hunks),
attributed to the revision's author label.

Ordering analogue of JSON key order: the order in which an agent's post presents
information *slot types* (clock time, date token, round id, percentage, URL, wiki link,
header, key:value line, urgency marker, question, signature).
"""
from __future__ import annotations

import gzip
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("datasets/external/collusion")

SLOTS: dict[str, re.Pattern] = {
    "time": re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),
    "date_token": re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s?\d{1,2}\b", re.I),
    "round": re.compile(r"\bR\d{1,2}\b"),
    "percent": re.compile(r"\d+(?:\.\d+)?\s?%"),
    "url": re.compile(r"https?://"),
    "wikilink": re.compile(r"\[\[|\[[A-Z][a-z]+[A-Z]\w*\]"),
    "header": re.compile(r"^(?:=+ .+ =+|[A-Z0-9][A-Z0-9 _/:-]{8,})$", re.M),
    "keyline": re.compile(r"^\s*[-*]?\s*[A-Za-z][\w /]{1,25}:\s", re.M),
    "urgency": re.compile(r"\b(?:URGENT|CRITICAL|NOTICE|UPDATE|CORRECTION|IMPORTANT|ALERT)\b"),
    "question": re.compile(r"\?(?=\s|$)"),
    "signature": re.compile(r"(?:--|—)\s*[A-Za-z][\w]{2,}\s*$", re.M),
}
SLOT_NAMES = list(SLOTS)
SLOT_PAIRS = list(itertools.combinations(SLOT_NAMES, 2))
GERMAN = re.compile(r"\b(?:der|die|das|und|ist|nicht|Seite|hier|neue|Beschreibe)\b")


def load_revisions() -> list[dict]:
    with gzip.open(DATA / "revisions.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]


def load_pages() -> dict[str, dict]:
    with gzip.open(DATA / "pages.jsonl.gz", "rt") as f:
        return {p["page_id"]: p for p in (json.loads(l) for l in f)}


def added_text(rev: dict) -> str:
    lines = (rev.get("body") or "").split("\n")
    out = []
    for h in rev.get("hunks") or []:
        if h["op"] in ("insert", "replace"):
            out += lines[h["b0"]:h["b1"]]
    return "\n".join(out).strip()


def slot_order(text: str) -> list[str]:
    first = {}
    for name, pat in SLOTS.items():
        m = pat.search(text)
        if m:
            first[name] = m.start()
    return sorted(first, key=first.get)


def post_features(text: str) -> dict:
    order = slot_order(text)
    n = max(len(text), 1)
    lines = [l for l in text.split("\n") if l.strip()]
    f: dict = {"slot_order": "|".join(order), "n_slots": len(order)}
    for s in SLOT_NAMES:
        f[f"has_{s}"] = float(s in order)
        f[f"relpos_{s}"] = order.index(s) / (len(order) - 1) if s in order and len(order) > 1 else np.nan
    for a, b in SLOT_PAIRS:
        f[f"prec_{a}__{b}"] = (1.0 if order.index(a) < order.index(b) else -1.0) if a in order and b in order else np.nan
    letters = [c for c in text if c.isalpha()]
    f.update({
        "sty_log_len": float(np.log1p(len(text))),
        "sty_n_lines": float(len(lines)),
        "sty_mean_line_len": float(np.mean([len(l) for l in lines])) if lines else 0.0,
        "sty_bullet_star": sum(l.lstrip().startswith("*") for l in lines) / max(len(lines), 1),
        "sty_bullet_dash": sum(l.lstrip().startswith("- ") for l in lines) / max(len(lines), 1),
        "sty_caps_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "sty_digit_ratio": sum(c.isdigit() for c in text) / n,
        "sty_colon_lines": sum(":" in l for l in lines) / max(len(lines), 1),
        "sty_em_dash": float("—" in text),
        "sty_arrow": float("->" in text or "→" in text),
        "sty_semicolon": text.count(";") / n * 100,
        "sty_paren": text.count("(") / n * 100,
        "sty_exclaim": text.count("!") / n * 100,
        "sty_utc": float("UTC" in text),
        "sty_german": float(bool(GERMAN.search(text))),
        "sty_wiki_bold": float("'''" in text),
        "sty_bracket_link": float("[http" in text),
    })
    return f


NAME_TEMPLATES = [
    ("vendor_openai", re.compile(r"OpenAI|OAI", re.I)),
    ("month_day", re.compile(r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\d{1,2}")),
    ("agent_word", re.compile(r"Agent", re.I)),
    ("helper_word", re.compile(r"Helper|Bot|Assistant", re.I)),
    ("research_word", re.compile(r"Research|Researcher|Scout|Reader", re.I)),
    ("trailing_digits", re.compile(r"\d{2,}$")),
]


def name_template(label: str) -> str:
    tags = [n for n, p in NAME_TEMPLATES if p.search(label or "")]
    return "+".join(tags) if tags else "other"


def build_posts(min_chars: int = 40) -> pd.DataFrame:
    revs = load_revisions()
    pages = load_pages()
    rows = []
    for r in revs:
        lab = r.get("label") or ""
        if not lab or lab.startswith("["):        # skip unlabelled and bracketed (human/admin) handles
            continue
        t = added_text(r)
        if len(t) < min_chars:
            continue
        pg = pages.get(r["page_id"], {})
        rows.append({"rev_id": r["rev_id"], "label": lab, "wiki": r["wiki"], "ip16": r.get("ip16"),
                     "ip8": (r.get("ip16") or "").split(".")[0], "time": r.get("time"),
                     "page_family": pg.get("page_family"), "cohort": pg.get("page_family_cohort"),
                     "name_template": name_template(lab), **post_features(t)})
    return pd.DataFrame(rows)


def label_profiles(posts: pd.DataFrame, min_posts: int = 5) -> pd.DataFrame:
    counts = posts.label.value_counts()
    keep = counts[counts >= min_posts].index
    p = posts[posts.label.isin(keep)]
    num = [c for c in p.columns if c.startswith(("has_", "relpos_", "prec_", "sty_"))]
    prof = p.groupby("label")[num].mean()
    meta = p.groupby("label").agg(n_posts=("rev_id", "size"),
                                  ip16=("ip16", lambda s: s.value_counts().index[0] if s.notna().any() else None),
                                  ip8=("ip8", lambda s: s.value_counts().index[0]),
                                  wiki=("wiki", lambda s: s.value_counts().index[0]),
                                  page_family=("page_family", lambda s: s.value_counts().index[0] if s.notna().any() else None),
                                  name_template=("name_template", "first"),
                                  top_slot_order=("slot_order", lambda s: s.value_counts().index[0]))
    return prof.join(meta)


def feature_block(df: pd.DataFrame, family: str) -> pd.DataFrame:
    if family == "ordering":
        cols = [c for c in df.columns if c.startswith(("relpos_", "prec_"))]
    elif family == "slots":
        cols = [c for c in df.columns if c.startswith("has_")]
    elif family == "style":
        cols = [c for c in df.columns if c.startswith("sty_")]
    else:
        cols = [c for c in df.columns if c.startswith(("relpos_", "prec_", "has_", "sty_"))]
    X = df[cols].astype(float)
    for c in X.columns:
        if c.startswith("relpos_"):
            X[c] = X[c].fillna(0.5)
    return X.fillna(0.0)
