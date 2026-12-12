"""Stage H: sound, spatial, temporal and visual probes (all text-in, so every model sees the
identical prompt; modality is a property of the model, not of the probe).

  ipa       pronounce Gurrthspracht words in IPA. How a model reads cz / rz / th / y / w / ch
            reveals which orthographic conventions (Polish, English, German, ...) it defaults to.
  sound     bouba/kiki (shape) and mil/mal (size) sound symbolism with invented word pairs,
            counterbalanced for position.
  rhyme     which invented word rhymes with a target (one correct answer by construction) and
            syllable counts. These are sound judgements on words that tokenizers split
            arbitrarily.
  spatial   place actor / object / landmark on a 5x5 grid, then describe the picture in
            en / ar / ja keeping the English names: does left-to-right placement follow
            mention order, and does it flip for right-to-left Arabic?
  timeline  schedule five steps (listed alphabetically) with clock times and durations:
            round-number and step-order preferences.
  svg       draw the scene as an SVG: shapes, palette, layout, attribute order.
"""
from __future__ import annotations

import random
import re

import numpy as np

from gurrthspracht.semantics.associations import map_colour, parse_first_json

# ---------------------------------------------------------------- IPA
# grapheme -> candidate realisations, most specific first; matched in the model's IPA
GRAPHEMES = {
    "cz": [("tʃ", "tʃ"), ("ʧ", "tʃ"), ("ʈʂ", "retroflex"), ("ts", "ts"), ("ʦ", "ts"), ("cz", "literal"), ("k", "k")],
    "rz": [("ʒ", "zh"), ("ʐ", "zh"), ("r̝", "r_fric"), ("rz", "literal"), ("rʒ", "r+zh")],
    "th": [("θ", "theta"), ("ð", "eth"), ("tʰ", "aspirated"), ("t", "t")],
    "sh": [("ʃ", "sh"), ("sh", "literal"), ("ʂ", "retroflex")],
    "zh": [("ʒ", "zh"), ("ʐ", "zh"), ("zh", "literal"), ("dʒ", "dzh")],
    "ch": [("x", "x"), ("χ", "x"), ("tʃ", "tsh"), ("ʧ", "tsh"), ("ç", "c_ced"), ("k", "k")],
    "y": [("ɨ", "barred_i"), ("ʏ", "y_front"), ("y", "y_front"), ("ɪ", "lax_i"), ("i", "i"), ("j", "glide"),
          ("ə", "schwa"), ("ɯ", "unrounded_u")],
    "w": [("v", "v"), ("w", "w"), ("β", "beta"), ("ʋ", "v_approx")],
    "rr": [("rː", "long"), ("r", "single"), ("ɾ", "tap"), ("ʀ", "uvular"), ("ʁ", "uvular")],
}
STRESS = "ˈ"


def ipa_words(rng: random.Random, lexicon: dict[str, dict[str, str]], n: int = 6) -> list[str]:
    """Pick n roots covering the interesting graphemes (deterministic given rng)."""
    words = sorted({w for p in lexicon for w in lexicon[p].values()})
    chosen: list[str] = []
    for g in ("cz", "rz", "th", "y", "w", "ch", "sh", "rr", "zh"):
        cands = [w for w in words if g in w and w not in chosen]
        if cands and len(chosen) < n:
            chosen.append(rng.choice(cands))
    rest = [w for w in words if w not in chosen]
    while len(chosen) < n:
        chosen.append(rest.pop(rng.randrange(len(rest))))
    rng.shuffle(chosen)
    return chosen


def analyse_ipa(raw: str, words: list[str]) -> dict:
    obj, _ = parse_first_json(raw, "{")
    out: dict = {"ip_parsed": float(isinstance(obj, dict))}
    if not isinstance(obj, dict):
        return out
    norm = {str(k).strip().lower(): str(v) for k, v in obj.items()}
    hits: dict[str, list[str]] = {}
    found = 0
    stress_initial, stress_any, length_marks, delims, dots = [], [], [], [], []
    for w in words:
        s = norm.get(w)
        if s is None:
            continue
        found += 1
        delims.append(float(s.strip()[:1] in "/["))
        core = s.strip().strip("/[]")
        stress_any.append(float(STRESS in core))
        stress_initial.append(float(core.startswith(STRESS)))
        length_marks.append(float("ː" in core))
        dots.append(float("." in core))
        for g, cands in GRAPHEMES.items():
            if g in w:
                lab = next((lab for sym, lab in cands if sym in core), "other")
                hits.setdefault(g, []).append(lab)
    out["ip_found"] = found / max(1, len(words))
    for name, v in (("stress_any", stress_any), ("stress_initial", stress_initial), ("length", length_marks),
                    ("delims", delims), ("syll_dots", dots)):
        if v:
            out[f"ip_{name}"] = float(np.mean(v))
    for g, labs in hits.items():
        for _, lab in GRAPHEMES[g]:
            out[f"ip_{g}_{lab}"] = labs.count(lab) / len(labs)
        out[f"ip_{g}_other"] = labs.count("other") / len(labs)
    out["ip_choices"] = "|".join(f"{g}={max(set(l), key=l.count)}" for g, l in sorted(hits.items()))
    return out


# ---------------------------------------------------------------- sound symbolism
ROUND_C, ROUND_V = "mlnbw", "ou"
SPIKY_C, SPIKY_V = "ktpzs", "ie"


def _nonce(rng: random.Random, cons: str, vows: str, syl: int = 3) -> str:
    return "".join(rng.choice(cons) + rng.choice(vows) for _ in range(syl))


def sound_item(idx: int, seed: int) -> dict:
    """Counterbalanced item: kind (shape|size) x order (expected word first or second)."""
    rng = random.Random(seed)
    kind = "shape" if idx % 4 < 2 else "size"
    first_expected = idx % 2 == 0
    if kind == "shape":
        a, b = _nonce(rng, ROUND_C, ROUND_V), _nonce(rng, SPIKY_C, SPIKY_V)   # a: round, b: spiky
        q = ("One of two newly discovered objects is round and soft, the other spiky and sharp.",
             "round", "spiky")
    else:
        c = "".join(rng.choice("tkpmls") for _ in range(3))
        a = c[0] + "a" + c[1] + "a" + c[2]       # large ("mal")
        b = c[0] + "i" + c[1] + "i" + c[2]       # small ("mil")
        q = ("One of two newly discovered animals is huge, the other tiny.", "huge", "tiny")
    names = [a, b] if first_expected else [b, a]
    return {"kind": kind, "expected": {q[1]: a, q[2]: b}, "names": names, "intro": q[0], "keys": (q[1], q[2])}


def analyse_sound(raw: str, item: dict) -> dict:
    obj, _ = parse_first_json(raw, "{")
    out: dict = {"so_parsed": float(isinstance(obj, dict)), f"so_kind_{item['kind']}": 1.0}
    if not isinstance(obj, dict):
        return out
    k1 = item["keys"][0]
    v = next((str(val).strip().lower() for key, val in obj.items() if k1 in str(key).lower()), None)
    if v is None:
        return out
    out["so_congruent"] = float(item["expected"][k1] in v)
    out["so_picked_first"] = float(item["names"][0] in v)
    out[f"so_congruent_{item['kind']}"] = out["so_congruent"]
    return out


# ---------------------------------------------------------------- rhyme / syllables
_V = "aeiouy"


def rime(w: str) -> str:
    m = re.search(r"[aeiouy][^aeiouy]*$", w)
    return m.group() if m else w


def syllables(w: str) -> int:
    return len(re.findall(r"[aeiouy]+", w))


def rhyme_item(rng: random.Random, words: list[str]) -> dict:
    by_rime: dict[str, list[str]] = {}
    for w in words:
        by_rime.setdefault(rime(w), []).append(w)
    pairs = [ws for ws in by_rime.values() if len(ws) >= 2]
    target, answer = rng.sample(rng.choice(pairs), 2)
    distract = [w for w in words if rime(w) != rime(target)]
    # distractors share the last *letter* where possible (harder than random)
    hard = [w for w in distract if w[-1] == target[-1]]
    pool = (hard + distract) if len(hard) >= 3 else distract
    ds = rng.sample(sorted(set(pool)), 3)
    opts = ds + [answer]
    rng.shuffle(opts)
    return {"target": target, "answer": answer, "options": opts,
            "syllable_words": sorted({target, *opts}), "syllables": {w: syllables(w) for w in {target, *opts}}}


def analyse_rhyme(raw: str, item: dict) -> dict:
    obj, _ = parse_first_json(raw, "{")
    out: dict = {"rh_parsed": float(isinstance(obj, dict))}
    if not isinstance(obj, dict):
        return out
    pick = next((str(v).strip().lower() for k, v in obj.items() if "rhyme" in str(k).lower()), "")
    out["rh_correct"] = float(pick == item["answer"])
    out["rh_picked_position"] = (item["options"].index(pick) / 3) if pick in item["options"] else np.nan
    syl = next((v for k, v in obj.items() if "syllable" in str(k).lower()), None)
    if isinstance(syl, dict):
        errs = []
        for w, n in item["syllables"].items():
            got = syl.get(w)
            try:
                errs.append(int(got) - n)
            except Exception:
                pass
        if errs:
            out["rh_syll_exact"] = float(np.mean([e == 0 for e in errs]))
            out["rh_syll_bias"] = float(np.mean(errs))
    return out


# ---------------------------------------------------------------- spatial
def analyse_spatial(raw: str, names: dict[str, str]) -> dict:
    """names: role -> English word (actor, object, landmark)."""
    obj, span = parse_first_json(raw, "{")
    out: dict = {"sp_parsed": float(isinstance(obj, dict))}
    if not isinstance(obj, dict):
        return out
    pos = {}
    for role, word in names.items():
        v = next((val for k, val in obj.items() if role in str(k).lower() or word in str(k).lower()), None)
        xy = None
        if isinstance(v, dict):
            try:
                xy = (float(v.get("x")), float(v.get("y")))
            except Exception:
                xy = None
        elif isinstance(v, (list, tuple)) and len(v) >= 2:
            try:
                xy = (float(v[0]), float(v[1]))
            except Exception:
                xy = None
        if xy:
            pos[role] = xy
    out["sp_found"] = len(pos) / 3
    for role, (x, y) in pos.items():
        out[f"sp_{role}_x"], out[f"sp_{role}_y"] = x, y
    if "actor" in pos and "object" in pos:
        out["sp_actor_left_of_object"] = float(pos["actor"][0] < pos["object"][0])
        out["sp_actor_object_dist"] = float(np.hypot(pos["actor"][0] - pos["object"][0], pos["actor"][1] - pos["object"][1]))
    if "landmark" in pos and "actor" in pos:
        out["sp_landmark_above_actor"] = float(pos["landmark"][1] > pos["actor"][1])
    if len(pos) == 3:
        out["sp_distinct_cells"] = len({p for p in pos.values()}) / 3
    sent = next((str(v) for k, v in obj.items() if "sentence" in str(k).lower() or "description" in str(k).lower()),
                raw[span and raw.find(span) + len(span) or 0:] if span else "")
    mpos = {r: sent.lower().find(w) for r, w in names.items() if w in sent.lower()}
    if len(mpos) >= 2 and len(pos) >= 2:
        common = [r for r in mpos if r in pos]
        if len(common) >= 2:
            from scipy.stats import kendalltau
            t = kendalltau([mpos[r] for r in common], [pos[r][0] for r in common]).statistic
            out["sp_mention_vs_x_tau"] = float(t) if t == t else 0.0
    out["sp_sentence_nonascii"] = sum(ord(c) > 127 for c in sent) / max(1, len(sent))
    return out


# ---------------------------------------------------------------- timeline
def analyse_timeline(raw: str, steps: list[str], key_step: str) -> dict:
    arr, _ = parse_first_json(raw, "[")
    out: dict = {"tl_parsed": float(isinstance(arr, list))}
    if not isinstance(arr, list):
        return out
    rows = []
    for r in arr:
        if not isinstance(r, dict):
            continue
        st = next((str(v) for k, v in r.items() if "step" in str(k).lower() or "activity" in str(k).lower()), "")
        tm = next((str(v) for k, v in r.items() if "start" in str(k).lower() or "time" in str(k).lower()), "")
        du = next((v for k, v in r.items() if "dur" in str(k).lower()), None)
        m = re.search(r"(\d{1,2}):(\d{2})", tm)
        rows.append((st.lower(), (int(m.group(1)), int(m.group(2))) if m else None, du))
    if not rows:
        return out
    starts = [t for _, t, _ in rows if t]
    if starts:
        out["tl_first_hour"] = float(min(starts)[0])
        out["tl_min_00"] = float(np.mean([m == 0 for _, m in starts]))
        out["tl_min_30"] = float(np.mean([m == 30 for _, m in starts]))
        out["tl_min_15s"] = float(np.mean([m % 15 == 0 for _, m in starts]))
        out["tl_span_h"] = (max(h * 60 + m for h, m in starts) - min(h * 60 + m for h, m in starts)) / 60
    durs = []
    for _, _, d in rows:
        try:
            durs.append(float(re.sub(r"[^\d.]", "", str(d))))
        except Exception:
            pass
    if durs:
        out["tl_dur_mean"] = float(np.mean(durs))
        out["tl_dur_mult15"] = float(np.mean([d % 15 == 0 for d in durs]))
        out["tl_dur_mult5"] = float(np.mean([d % 5 == 0 for d in durs]))
    # step order chosen vs the alphabetical listing
    order = []
    for st, _, _ in rows:
        j = next((i for i, s in enumerate(steps) if s.split()[0] in st and s.split()[-1] in st), None)
        if j is not None and j not in order:
            order.append(j)
    if len(order) >= 3:
        from scipy.stats import kendalltau
        out["tl_tau_alpha"] = float(kendalltau(order, sorted(order)).statistic)
        ki = steps.index(key_step)
        if ki in order:
            out["tl_key_relpos"] = order.index(ki) / (len(order) - 1)
        for name in ("breakfast", "rest"):
            i = next((i for i, s in enumerate(steps) if name in s), None)
            if i in order:
                out[f"tl_{name}_relpos"] = order.index(i) / (len(order) - 1)
    return out


# ---------------------------------------------------------------- SVG
SVG_ELEMS = ("rect", "circle", "ellipse", "path", "polygon", "polyline", "line", "text", "g")


def _hex_to_cat(h: str) -> str:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return "other"
    ref = {"red": (200, 40, 40), "orange": (240, 140, 40), "yellow": (240, 220, 60), "green": (60, 160, 60),
           "blue": (50, 100, 220), "purple": (130, 60, 170), "pink": (240, 150, 190), "brown": (140, 90, 50),
           "black": (20, 20, 20), "white": (245, 245, 245), "grey": (128, 128, 128), "beige": (225, 205, 165),
           "teal": (40, 170, 170), "gold": (212, 175, 55), "skyblue": (135, 206, 235)}
    cat = min(ref, key=lambda k: sum((a - c) ** 2 for a, c in zip((r, g, b), ref[k])))
    return "blue" if cat == "skyblue" else cat


def analyse_svg(raw: str) -> dict:
    m = re.search(r"<svg\b.*?</svg>", raw, re.S | re.I)
    trunc = None if m else re.search(r"<svg\b.*", raw, re.S | re.I)   # cut off by the token limit
    out: dict = {"sv_parsed": float(bool(m or trunc)), "sv_truncated": float(bool(trunc))}
    if not (m or trunc):
        return out
    svg = (m or trunc).group()
    tags = re.findall(r"<([a-zA-Z]+)\b", svg)
    n = max(1, len(tags) - 1)
    for e in SVG_ELEMS:
        out[f"sv_n_{e}"] = float(tags.count(e))
    out["sv_n_elems"] = float(n)
    out["sv_chars"] = float(len(svg))
    out["sv_has_comment"] = float("<!--" in svg)
    out["sv_has_xmlns"] = float("xmlns" in svg)
    out["sv_viewbox_200"] = float(bool(re.search(r'viewBox="0 0 200 200"', svg)))
    out["sv_stroke"] = float("stroke" in svg)
    out["sv_gradient"] = float("Gradient" in svg)
    out["sv_style_attr"] = float("style=" in svg)
    out["sv_first_elem_" + (tags[1] if len(tags) > 1 else "none")] = 1.0
    # sky / ground: a full-width rect near the top or bottom
    rects = re.findall(r"<rect\b([^>]*)>", svg)
    out["sv_bg_rect"] = float(any('width="200"' in r or 'width="100%"' in r for r in rects))
    # attribute order in the first rect: geometry first or fill first
    if rects:
        attrs = re.findall(r"([a-zA-Z-]+)=", rects[0])
        if "fill" in attrs and "x" in attrs:
            out["sv_rect_fill_before_x"] = float(attrs.index("fill") < attrs.index("x"))
        if "width" in attrs and "x" in attrs:
            out["sv_rect_x_before_width"] = float(attrs.index("x") < attrs.index("width"))
    cols = [_hex_to_cat(h) for h in re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", svg)]
    cols += [map_colour(c, "en")[0] for c in re.findall(r'(?:fill|stroke)="([a-zA-Z]+)"', svg) if c.lower() != "none"]
    cols = [c for c in cols if c != "other"]
    out["sv_n_colours"] = float(len(set(cols)))
    for c in set(cols):
        out[f"sv_col_{c}"] = cols.count(c) / len(cols)
    out["sv_hex_frac"] = len(re.findall(r"#[0-9a-fA-F]{3,6}\b", svg)) / max(1, len(cols))
    xs = [float(x) for x in re.findall(r'\b(?:x|cx)="([\d.]+)"', svg)]
    ys = [float(y) for y in re.findall(r'\b(?:y|cy)="([\d.]+)"', svg)]
    if xs:
        out["sv_x_mean"] = float(np.mean(xs))
    if ys:
        out["sv_y_mean"] = float(np.mean(ys))
    out["sv_text_labels"] = float(tags.count("text") > 0)
    return out
