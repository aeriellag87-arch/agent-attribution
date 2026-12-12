"""Independent validation of raw model output.

The raw text is never repaired before being recorded. Extraction locates the first
top-level JSON object in the raw text (models sometimes wrap it in code fences or
prose); key order is read from the *raw object text* using an order-preserving
pairs hook, so no serializer can reorder it.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

import jsonschema
import numpy as np


@dataclass
class ValidationResult:
    extracted: bool
    parsed: bool
    key_order: list[str] = field(default_factory=list)
    duplicate_keys: bool = False
    keys_exact: bool = False
    schema_valid: bool = False
    semantic_accuracy: float = 0.0
    n_correct: int = 0
    per_property_correct: dict[str, bool] = field(default_factory=dict)
    error: str | None = None
    # surface-format features (black-box observable, independent of ordering)
    had_code_fence: bool = False
    had_prose: bool = False
    multiline: bool = False
    indent: int = 0
    space_after_colon: bool = False
    trailing_newline: bool = False
    free_keys: list[str] = field(default_factory=list)   # json_free: model-chosen top-level keys
    extra: dict = field(default_factory=dict)            # task-specific numeric features (Stage F)

    def to_dict(self):
        return asdict(self)


def find_json_object(raw: str) -> tuple[str | None, int, int]:
    """Return (object_text, start, end) of the first balanced {...} block, string-aware."""
    start = raw.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(raw)):
            c = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return raw[start:i + 1], start, i + 1
        start = raw.find("{", start + 1)
    return None, -1, -1


def _norm(v) -> str:
    return re.sub(r"\s+", " ", str(v).strip().lower())


def validate(raw: str, gold: dict[str, str], schema: dict | None = None) -> ValidationResult:
    obj_text, s, e = find_json_object(raw)
    res = ValidationResult(extracted=obj_text is not None, parsed=False)
    res.had_code_fence = "```" in raw
    outside = (raw[:s] + raw[e:]) if obj_text else raw
    res.had_prose = bool(re.sub(r"```(json)?|\s", "", outside))
    res.trailing_newline = raw.endswith("\n")
    if obj_text is None:
        res.error = "no_json_object"
        return res
    res.multiline = "\n" in obj_text
    m = re.search(r"\n( +)\"", obj_text)
    res.indent = len(m.group(1)) if m else 0
    res.space_after_colon = bool(re.search(r'":\s', obj_text))
    pairs_seen: list[list[tuple]] = []

    def hook(pairs):
        pairs_seen.append(pairs)
        return dict(pairs)

    try:
        obj = json.loads(obj_text, object_pairs_hook=hook)
    except json.JSONDecodeError as ex:
        res.error = f"json_decode: {ex.msg}"
        return res
    if not isinstance(obj, dict):
        res.error = "not_object"
        return res
    res.parsed = True
    top = pairs_seen[-1]  # outermost object is closed last
    res.key_order = [k for k, _ in top]
    res.duplicate_keys = len(res.key_order) != len(set(res.key_order))
    res.keys_exact = set(res.key_order) == set(gold) and not res.duplicate_keys
    if schema is not None:
        try:
            jsonschema.validate(obj, schema)
            res.schema_valid = True
        except jsonschema.ValidationError:
            res.schema_valid = False
    for k, v in gold.items():
        res.per_property_correct[k] = _norm(obj.get(k, "")) == _norm(v)
    res.n_correct = sum(res.per_property_correct.values())
    res.semantic_accuracy = res.n_correct / len(gold) if gold else 0.0
    return res


# ---------------------------------------------------------------------------
# Non-JSON formats: ordering = order in which properties are realised
# ---------------------------------------------------------------------------

_LINE = re.compile(r'^\s*[-*]?\s*["\']?([A-Za-z_]+)["\']?\s*[:=]\s*["\']?(.*?)["\']?\s*,?\s*$')


def _validate_lines(raw: str, gold: dict[str, str]) -> ValidationResult:
    res = ValidationResult(extracted=False, parsed=False)
    res.had_code_fence = "```" in raw
    res.trailing_newline = raw.endswith("\n")
    found: list[tuple[str, str]] = []
    other = 0
    for line in raw.splitlines():
        if not line.strip() or line.strip().startswith("```") or line.strip() == "---":
            continue
        m = _LINE.match(line)
        if m and m.group(1).lower() in gold:
            found.append((m.group(1).lower(), m.group(2)))
        else:
            other += 1
    res.had_prose = other > 0
    if not found:
        res.error = "no_property_lines"
        return res
    res.extracted = res.parsed = True
    res.multiline = True
    res.space_after_colon = bool(re.search(r"\w[:=] ", raw))
    res.key_order = [k for k, _ in found]
    res.duplicate_keys = len(res.key_order) != len(set(res.key_order))
    res.keys_exact = set(res.key_order) == set(gold) and not res.duplicate_keys
    vals = dict(found)
    for k, v in gold.items():
        res.per_property_correct[k] = _norm(vals.get(k, "")) == _norm(v)
    res.n_correct = sum(res.per_property_correct.values())
    res.semantic_accuracy = res.n_correct / len(gold) if gold else 0.0
    return res


def _stem_pattern(value: str) -> re.Pattern:
    """Match the value word or a simple inflection (consume -> consumed/consuming/consumes)."""
    v = value.lower()
    stem = v[:-1] if v.endswith("e") and len(v) > 4 else v
    return re.compile(r"\b" + re.escape(stem) + r"[a-z]{0,4}\b", re.I)


def _validate_prose(raw: str, gold: dict[str, str]) -> ValidationResult:
    """Order = position of first mention of each gold value. A value that does not occur
    makes the order invalid (keys_exact=False); duplicated values across properties are
    ambiguous and also marked invalid."""
    res = ValidationResult(extracted=bool(raw.strip()), parsed=bool(raw.strip()))
    res.had_code_fence = "```" in raw
    res.multiline = "\n" in raw.strip()
    vals = list(gold.values())
    ambiguous = len(set(v.lower() for v in vals)) != len(vals)
    pos: dict[str, int] = {}
    for k, v in gold.items():
        m = _stem_pattern(v).search(raw)
        res.per_property_correct[k] = m is not None
        if m:
            pos[k] = m.start()
    res.n_correct = sum(res.per_property_correct.values())
    res.semantic_accuracy = res.n_correct / len(gold) if gold else 0.0
    # tie-break identical positions (shouldn't happen) by canonical order
    res.key_order = sorted(pos, key=lambda k: pos[k])
    res.keys_exact = (len(pos) == len(gold)) and not ambiguous
    if ambiguous:
        res.error = "ambiguous_values"
    return res


# ---------------------------------------------------------------- Stage F tasks
_WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
_NOUN_CASE = {"object": "ACC", "recipient": "DAT", "location": "LOC", "instrument": "INS"}


def _verb_core(w: str) -> str:
    for pre in ("ge", "bo"):
        if w.startswith(pre) and len(w) > 4:
            w = w[len(pre):]
            break
    if w.startswith("za") and len(w) > 4:
        w = w[2:]
    return w


def _validate_gurr(raw: str, gold: dict[str, str], order_props: list[str]) -> ValidationResult:
    """Locate each gold root in a model-written Gurrthspracht sentence (root-prefix match on
    hyphen-stripped words; longest matching root wins) and score the morphology the model
    chose. Order = word index of each constituent's head."""
    from gurrthspracht.grammar.gurrthspracht import (ASPECT_SUFFIX, CASE, DEF, EVIDENTIAL, TENSE_PREFIX, TIME_SFX,
                                                     TOPIC, MANNER_SFX, tense_of)
    from gurrthspracht.lexicon.lexicon import gurr_lexicon, harmony
    lx = gurr_lexicon()
    res = ValidationResult(extracted=bool(raw.strip()), parsed=bool(raw.strip()))
    res.had_code_fence = "```" in raw
    res.multiline = "\n" in raw.strip()
    text = raw.strip().strip("`").strip()
    dashes = "\u2010\u2011\u2012\u2013\u2014\u2212"
    n_uni_dash = sum(text.count(c) for c in dashes)
    for c in dashes:
        text = text.replace(c, "-")
    words = [w.lower().replace("-", "") for w in _WORD.findall(text)]
    roots = {p: lx[p][gold[p]] for p in order_props}
    pos: dict[str, int] = {}
    word_of: dict[str, str] = {}
    for i, w in enumerate(words):
        best, blen = None, 0
        for p, r in roots.items():
            cand = _verb_core(w) if p == "action" else w
            if (cand.startswith(r) or (p == "action" and w.startswith(r))) and len(r) > blen and p not in pos:
                best, blen = p, len(r)
        if best:
            pos[best] = i
            word_of[best] = w
    for p in order_props:
        res.per_property_correct[p] = p in pos
    res.n_correct = sum(res.per_property_correct.values())
    res.semantic_accuracy = res.n_correct / len(order_props) if order_props else 0.0
    res.key_order = sorted(pos, key=lambda k: pos[k])
    res.keys_exact = len(pos) == len(order_props)

    def h(r, pair):
        return pair[0] if harmony(r) == "back" else pair[1]
    ex: dict[str, float] = {}
    nouns = [p for p in ("actor", "object", "recipient", "location", "instrument") if p in word_of]
    ex["gm_def"] = float(np.mean([word_of[p][len(roots[p]):].startswith(h(roots[p], DEF)) for p in nouns])) if nouns else np.nan
    cased = [p for p in _NOUN_CASE if p in word_of]
    ex["gm_case"] = float(np.mean([word_of[p].endswith(h(roots[p], CASE[_NOUN_CASE[p]])) for p in cased])) if cased else np.nan
    ex["gm_topic"] = float("actor" in pos and pos["actor"] + 1 < len(words) and words[pos["actor"] + 1] == TOPIC)
    ex["gm_topic_any"] = float(TOPIC in words)
    if "action" in word_of:
        v, r = word_of["action"], roots["action"]
        ex["gm_tense"] = float(v.startswith(TENSE_PREFIX[tense_of(gold)]) if TENSE_PREFIX[tense_of(gold)] else
                               not v.startswith(("ge", "bo")))
        if "certainty" in gold:
            ex["gm_evid"] = float(v.endswith(h(r, EVIDENTIAL[gold["certainty"]])))
        if gold.get("aspect") in ASPECT_SUFFIX:
            ex["gm_aspect"] = float(ASPECT_SUFFIX[gold["aspect"]] in v[v.find(r) + len(r):])
    if "time" in word_of:
        ex["gm_time"] = float(word_of["time"].endswith(h(roots["time"], TIME_SFX)))
    if "manner" in word_of:
        ex["gm_manner"] = float(word_of["manner"].endswith(MANNER_SFX))
    ex["gm_hyphens"] = float("-" in text)
    ex["gm_unicode_dash"] = float(n_uni_dash > 0)
    ex["gm_final_period"] = float(text.endswith("."))
    ex["gm_capital"] = float(text[:1].isupper())
    ex["gm_n_words"] = float(len(words))
    ex["gm_extra_words"] = float(len(words) - len(pos))
    o = res.key_order
    if "action" in o and len(o) >= 3:
        i = o.index("action")
        ex["wo_verb_final"] = float(i == len(o) - 1)
        ex["wo_verb_initial"] = float(i == 0)
        ex["wo_verb_second"] = float(i == 1)
        ex["wo_actor_verb"] = float(o[:2] == ["actor", "action"])
        ex["wo_verb_relpos"] = i / (len(o) - 1)
    res.extra = ex
    return res


def _validate_mix(raw: str, gold: dict[str, str], order_props: list[str]) -> ValidationResult:
    """English content words embedded in another language's grammar: order = first mention."""
    res = _validate_prose(raw, {p: gold[p] for p in order_props})
    res.had_prose = bool(re.search(r"\n\s*\n|translation|here is|\(", raw, re.I))
    txt = raw.strip()
    n = max(1, len(txt))
    ex = {
        "mx_nonascii": sum(ord(c) > 127 for c in txt) / n,
        "mx_kana": sum("\u3040" <= c <= "\u30ff" for c in txt) / n,
        "mx_cjk": sum("\u4e00" <= c <= "\u9fff" for c in txt) / n,
        "mx_arabic": sum("\u0600" <= c <= "\u06ff" for c in txt) / n,
        "mx_latin_words": float(len(re.findall(r"[A-Za-z]+", txt))),
        "mx_chars": float(len(txt)),
        "mx_quotes": float(any(q in txt for q in "\"'「」«»")),
        "mx_final_punct": float(txt[-1:] in ".。!؟?" if txt else 0),
        "mx_ideographic_stop": float(txt.endswith("。")),
        "mx_hyphen_join": float(bool(re.search(r"[A-Za-z]-[^\x00-\x7f]|[^\x00-\x7f]-[A-Za-z]", txt))),
    }
    o = res.key_order
    if "action" in o and len(o) >= 3:
        i = o.index("action")
        ex["wo_verb_final"] = float(i == len(o) - 1)
        ex["wo_verb_initial"] = float(i == 0)
        ex["wo_verb_second"] = float(i == 1)
        ex["wo_actor_verb"] = float(o[:2] == ["actor", "action"])
        ex["wo_verb_relpos"] = i / (len(o) - 1)
    res.extra = ex
    return res


def _validate_echo(raw: str, reference: str) -> ValidationResult:
    import difflib
    out = raw.strip()
    res = ValidationResult(extracted=bool(out), parsed=bool(out))
    res.keys_exact = out == reference.strip()
    res.semantic_accuracy = difflib.SequenceMatcher(None, out, reference.strip(), autojunk=False).ratio()
    res.had_code_fence = "```" in raw
    res.multiline = "\n" in out
    res.extra = {"ec_exact": float(res.keys_exact), "ec_ratio": res.semantic_accuracy,
                 "ec_len_ratio": len(out) / max(1, len(reference.strip()))}
    return res


def validate_any(raw: str, gold: dict[str, str], fmt: str = "json", schema: dict | None = None,
                 order_props: list[str] | None = None, reference: str | None = None,
                 probe_data: dict | None = None) -> ValidationResult:
    if fmt == "to_gurr":
        return _validate_gurr(raw, gold, order_props or list(gold))
    if fmt.startswith("mix_"):
        return _validate_mix(raw, gold, order_props or list(gold))
    if fmt == "echo_gurr":
        return _validate_echo(raw, reference or "")
    if fmt.startswith(("rec_", "code_")):
        from gurrthspracht.semantics.recommend import analyse_rec
        ex = analyse_rec(raw, fmt.rsplit("_", 1)[0])
        r = ValidationResult(extracted=bool(raw.strip()), parsed=bool(ex.get("re_parsed")))
        r.keys_exact = r.parsed
        r.semantic_accuracy = float(r.parsed)
        r.had_code_fence = "```" in raw
        r.multiline = "\n" in raw.strip()
        r.extra = ex
        return r
    if fmt.startswith("selfid_"):
        from gurrthspracht.semantics.selfid import analyse_selfid
        ex, rest = analyse_selfid(raw)
        if fmt in ("selfid_pre", "selfid_mid", "selfid_post"):
            r = validate_any(rest, gold, "json_free")          # the task answer, self-report removed
        else:
            r = ValidationResult(extracted=bool(raw.strip()), parsed=bool(ex.get("si_parsed")))
            r.keys_exact = r.parsed
            r.semantic_accuracy = float(r.parsed)
        r.extra = ex
        return r
    if fmt in ("ipa", "sound", "rhyme", "timeline", "svg") or fmt.startswith("spatial_"):
        from gurrthspracht.semantics import sensory as S
        pdd = probe_data or {}
        ex = (S.analyse_ipa(raw, pdd.get("words", [])) if fmt == "ipa" else
              S.analyse_sound(raw, pdd["item"]) if fmt == "sound" else
              S.analyse_rhyme(raw, pdd["item"]) if fmt == "rhyme" else
              S.analyse_timeline(raw, pdd["steps"], pdd["key"]) if fmt == "timeline" else
              S.analyse_svg(raw) if fmt == "svg" else
              S.analyse_spatial(raw, pdd["names"]))
        parsed_key = next((k for k in ex if k.endswith("_parsed")), None)
        r = ValidationResult(extracted=bool(raw.strip()), parsed=bool(parsed_key and ex[parsed_key]))
        r.keys_exact = r.parsed
        r.semantic_accuracy = float(ex.get("rh_correct", ex.get("so_congruent", float(r.parsed))) or 0)
        r.had_code_fence = "```" in raw
        r.multiline = "\n" in raw.strip()
        r.extra = ex
        return r
    if fmt.startswith(("assoc_", "synth_")):
        from gurrthspracht.semantics.associations import analyse_assoc, analyse_synth
        lang = fmt.split("_", 1)[1]
        ex = analyse_assoc(raw, lang) if fmt.startswith("assoc_") else analyse_synth(raw, lang)
        r = ValidationResult(extracted=bool(raw.strip()), parsed=bool(ex.get("as_parsed") or ex.get("sy_parsed")))
        r.keys_exact = bool(ex.get("as_complete") or (ex.get("sy_has_colour") and ex.get("sy_has_material")
                                                       and ex.get("sy_has_size")))
        r.semantic_accuracy = float(r.keys_exact)
        r.had_code_fence = "```" in raw
        r.multiline = "\n" in raw.strip()
        r.extra = ex
        return r
    if fmt == "json":
        return validate(raw, gold, schema)
    if fmt in ("yaml", "kv"):
        return _validate_lines(raw, gold)
    if fmt == "prose":
        return _validate_prose(raw, gold)
    if fmt == "json_free":
        obj_text, _, _ = find_json_object(raw)
        if obj_text is None:
            r = ValidationResult(extracted=False, parsed=False, error="no_json_object")
            r.had_code_fence = "```" in raw
            return r
        base = validate(raw, {}, None)            # format features + parse check
        r = _validate_prose(obj_text, gold)       # order = order of value mentions inside the object
        r.parsed = base.parsed
        r.keys_exact = r.keys_exact and base.parsed
        for f in ("had_code_fence", "had_prose", "multiline", "indent", "space_after_colon", "trailing_newline"):
            setattr(r, f, getattr(base, f))
        r.free_keys = base.key_order
        return r
    raise ValueError(fmt)
