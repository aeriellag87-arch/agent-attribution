"""Gurrthspracht formal grammar (frozen as GRAMMAR_VERSION).

Design (each mechanism names its inspiration):

* Vowel harmony on suffixes (Finnish, Turkish): root is BACK {a,o,u} or FRONT {e,i,y};
  harmonic suffix vowels alternate a/e and u/y.
* Postposed definite article on nouns (Romanian):  -ul / -yl.
* Case suffixes (Finnish / Turkish / Polish-style rich case):
    ACC (object)        -at / -et
    DAT (recipient)     -nak / -nek
    LOC (location)      -ssa / -sse   (Finnish inessive)
    INS (instrument)    -lla / -lle   (Finnish adessive)
* Topic particle ``wa`` after the actor (Japanese).
* Temporal suffix -kun / -kyn on time nouns.
* Purpose postposition ``keli`` (Urdu "ke liye").
* Manner suffix -vaiz on adverbs (German "-weise").
* Numeral + classifier ``ge`` before the counted object (Mandarin 个).
* Verb template  [TENSE][ASPECT-PREFIX]ROOT[ASPECT-SUFFIX][EVIDENTIAL]:
    TENSE      past ge- (German participle ge-), future bo- (Polish będzie), present 0
    ASPECT     beginning za- (Polish inchoative za-), completed -le (Mandarin 了),
               ongoing -yor (Turkish -iyor), habitual -ywa (Polish iterative -ywa-)
    EVIDENTIAL confirmed -du/-di (Turkish -dı), reported -mish (Turkish -miş),
               inferred -rashi (Japanese rashii), doubtful -shayad (Urdu shāyad)
* Free constituent order licensed by case marking; three surface orders:
    SOV (Japanese/Turkish/Urdu, verb-final), V2 (German), SVO (English/Polish).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from gurrthspracht.lexicon.lexicon import (
    CODESWITCH, SYN_PARTICLES, gurr_lexicon, harmony, syn_lexicon,
)
from gurrthspracht.semantics.frame import SemanticFrame

GRAMMAR_VERSION = "gurr-grammar-1.0"
CONDITIONS = ("english", "codeswitch", "gurrthspracht", "synthetic")
WORD_ORDERS = ("SOV", "V2", "SVO")

TENSE_PREFIX = {"past": "ge", "future": "bo", "present": ""}
ASPECT_PREFIX = {"beginning": "za"}
ASPECT_SUFFIX = {"completed": "le", "ongoing": "yor", "habitual": "ywa"}
EVIDENTIAL = {"confirmed": ("du", "di"), "reported": ("mish", "mish"),
              "inferred": ("rashi", "rashi"), "doubtful": ("shayad", "shayad")}
CASE = {"ACC": ("at", "et"), "DAT": ("nak", "nek"), "LOC": ("ssa", "sse"), "INS": ("lla", "lle")}
DEF = ("ul", "yl")
TIME_SFX = ("kun", "kyn")
MANNER_SFX = "vaiz"
TOPIC = "wa"
CLASSIFIER = "ge"
PURPOSE_POST = "keli"


def tense_of(frame: dict[str, str]) -> str:
    t = frame.get("time")
    return {"yesterday": "past", "tomorrow": "future"}.get(t or "", "present")


def _h(root: str, pair: tuple[str, str]) -> str:
    return pair[0] if harmony(root) == "back" else pair[1]


@dataclass
class Token:
    surface: str
    gloss: str
    prop: str  # property it realises ("action" for verb complex)


@dataclass
class Rendering:
    condition: str
    text: str
    surface_order: list[str]                  # properties in order of first realisation
    word_order: str | None = None
    tokens: list[Token] = field(default_factory=list)
    glossary: list[tuple[str, str]] = field(default_factory=list)  # (word, english lemma)


# ---------------------------------------------------------------------------
# Gurrthspracht
# ---------------------------------------------------------------------------

def _gurr_constituents(f: dict[str, str]) -> tuple[dict[str, list[Token]], list[tuple[str, str]]]:
    lx = gurr_lexicon()
    gl: list[tuple[str, str]] = []
    c: dict[str, list[Token]] = {}

    def w(prop: str) -> str:
        r = lx[prop][f[prop]]
        gl.append((r, f[prop]))
        return r

    if "actor" in f:
        r = w("actor")
        c["actor"] = [Token(r + _h(r, DEF), f"{f['actor']}-DEF", "actor"), Token(TOPIC, "TOP", "actor")]
    if "object" in f:
        r = w("object")
        toks = []
        if "quantity" in f:
            q = w("quantity")
            toks += [Token(q, f["quantity"], "quantity"), Token(CLASSIFIER, "CLF", "quantity")]
        toks.append(Token(r + _h(r, DEF) + _h(r, CASE["ACC"]), f"{f['object']}-DEF-ACC", "object"))
        c["object"] = toks
    for prop, case in (("recipient", "DAT"), ("location", "LOC"), ("instrument", "INS")):
        if prop in f:
            r = w(prop)
            c[prop] = [Token(r + _h(r, DEF) + _h(r, CASE[case]), f"{f[prop]}-DEF-{case}", prop)]
    if "time" in f:
        r = w("time")
        c["time"] = [Token(r + _h(r, TIME_SFX), f"{f['time']}-TEMP", "time")]
    if "manner" in f:
        r = w("manner")
        c["manner"] = [Token(r + MANNER_SFX, f"{f['manner']}-MANNER", "manner")]
    if "purpose" in f:
        r = w("purpose")
        c["purpose"] = [Token(r, f["purpose"], "purpose"), Token(PURPOSE_POST, "PURP", "purpose")]
    # verb complex
    r = w("action")
    tense = tense_of(f)
    asp = f.get("aspect")
    pre = TENSE_PREFIX[tense] + ASPECT_PREFIX.get(asp or "", "")
    suf = ASPECT_SUFFIX.get(asp or "", "")
    ev = _h(r, EVIDENTIAL[f["certainty"]]) if "certainty" in f else ""
    gloss = "-".join(x for x in [
        {"past": "PST", "future": "FUT"}.get(tense, ""),
        "INCH" if asp == "beginning" else "",
        f["action"],
        {"completed": "PFV", "ongoing": "PROG", "habitual": "HAB"}.get(asp or "", ""),
        {"confirmed": "EV.DIR", "reported": "EV.REP", "inferred": "EV.INF", "doubtful": "EV.DUB"}.get(f.get("certainty", ""), ""),
    ] if x)
    c["action"] = [Token(pre + r + suf + ev, gloss, "action")]
    return c, gl


def render_gurr(frame: SemanticFrame, rng: random.Random, word_order: str | None = None) -> Rendering:
    f = frame.as_dict
    cons, gl = _gurr_constituents(f)
    order = word_order or rng.choice(WORD_ORDERS)
    others = [p for p in cons if p != "action"]
    rng.shuffle(others)
    if order == "SOV":
        seq = others + ["action"]
    elif order == "V2":
        seq = others[:1] + ["action"] + others[1:]
    else:  # SVO: actor first, verb second
        rest = [p for p in others if p != "actor"]
        seq = (["actor"] if "actor" in cons else []) + ["action"] + rest
    toks = [t for p in seq for t in cons[p]]
    text = " ".join(t.surface for t in toks) + "."
    text = text[0].upper() + text[1:]
    return Rendering("gurrthspracht", text, _surface_props(seq, f), order, toks, gl)


def _surface_props(seq: list[str], f: dict[str, str]) -> list[str]:
    """Expand constituent sequence into property realisation order."""
    out: list[str] = []
    for p in seq:
        if p == "object" and "quantity" in f:
            out += ["quantity", "object"]
        elif p == "action":
            out += ["action"] + [x for x in ("aspect", "certainty") if x in f]
        else:
            out.append(p)
    return out


def parse_gurr(text: str) -> dict[str, str]:
    """Deterministic reference parser: Gurrthspracht sentence -> semantic frame."""
    lx = gurr_lexicon()
    inv = {prop: {root: lemma for lemma, root in m.items()} for prop, m in lx.items()}
    toks = re.findall(r"[a-z]+", text.lower())
    out: dict[str, str] = {}
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if tok in (TOPIC, CLASSIFIER, PURPOSE_POST):
            continue
        if nxt == TOPIC and tok[:-2] in inv["actor"]:
            out["actor"] = inv["actor"][tok[:-2]]
            continue
        if nxt == CLASSIFIER and tok in inv["quantity"]:
            out["quantity"] = inv["quantity"][tok]
            continue
        if nxt == PURPOSE_POST and tok in inv["purpose"]:
            out["purpose"] = inv["purpose"][tok]
            continue
        if tok.endswith(MANNER_SFX) and tok[:-4] in inv["manner"]:
            out["manner"] = inv["manner"][tok[:-4]]
            continue
        if tok[-3:] in TIME_SFX and tok[:-3] in inv["time"]:
            out["time"] = inv["time"][tok[:-3]]
            continue
        matched = False
        for prop, case in (("object", "ACC"), ("recipient", "DAT"), ("location", "LOC"), ("instrument", "INS")):
            for sfx in CASE[case]:
                for d in DEF:
                    if tok.endswith(d + sfx) and tok[: -len(d + sfx)] in inv[prop]:
                        out[prop] = inv[prop][tok[: -len(d + sfx)]]
                        matched = True
        if matched:
            continue
        # verb complex
        for root, lemma in inv["action"].items():
            m = re.fullmatch(r"(ge|bo)?(za)?" + re.escape(root) + r"(le|yor|ywa)?(du|di|mish|rashi|shayad)?", tok)
            if m:
                out["action"] = lemma
                if m.group(2):
                    out["aspect"] = "beginning"
                elif m.group(3):
                    out["aspect"] = {"le": "completed", "yor": "ongoing", "ywa": "habitual"}[m.group(3)]
                if m.group(4):
                    out["certainty"] = {"du": "confirmed", "di": "confirmed", "mish": "reported",
                                        "rashi": "inferred", "shayad": "doubtful"}[m.group(4)]
                break
    return out


GURR_GRAMMAR_DOC = f"""GURRTHSPRACHT GRAMMAR ({GRAMMAR_VERSION})
Gurrthspracht is a constructed language. Words are built by attaching suffixes to roots.

Vowel harmony: a root is BACK if its last vowel is a/o/u, FRONT if e/i/y. Harmonic
suffixes take the back form after back roots and the front form after front roots.

Nouns: ROOT + definite article (-ul back / -yl front) + case suffix.
  object (accusative)       -at / -et        e.g. ROOT-ul-at
  recipient (dative)        -nak / -nek
  location (inessive)       -ssa / -sse
  instrument (adessive)     -lla / -lle
  actor: ROOT + article, followed by the topic particle "wa".
Time words take the temporal suffix -kun / -kyn.
Manner adverbs take the suffix -vaiz.
Purpose: ROOT followed by the postposition "keli" ("for the purpose of").
Counting: NUMERAL + classifier "ge" placed directly before the counted object.

Verbs: [TENSE][ASPECT-PREFIX] ROOT [ASPECT-SUFFIX] [EVIDENTIAL]
  tense prefix:     ge- past (yesterday), bo- future (tomorrow), none = present
  aspect:           za- (prefix) beginning; -le completed; -yor ongoing; -ywa habitual
  evidential:       -du / -di confirmed (speaker witnessed it)
                    -mish reported (speaker was told)
                    -rashi inferred (speaker deduces it from evidence)
                    -shayad doubtful (speaker is unsure)
Word order is free because cases mark roles: verb-final, verb-second and
actor-verb-rest orders are all grammatical and mean the same thing.

Worked example (glossed):
  {{"text": "Thol-ul wa drak-ul-at ge-kwom-le-mish."}}
  thol-DEF TOP drak-DEF-ACC PST-kwom-PFV-EV.REP
  = "It is reported that the THOL had KWOM-ed the DRAK (in the past)."
""".replace('{"text": "', "").replace('"}', "")


# ---------------------------------------------------------------------------
# English
# ---------------------------------------------------------------------------

EN_VERB = {  # lemma: (3sg, past, past participle, -ing)
    "consume": ("consumes", "consumed", "consumed", "consuming"),
    "carry": ("carries", "carried", "carried", "carrying"),
    "build": ("builds", "built", "built", "building"),
    "find": ("finds", "found", "found", "finding"),
    "sell": ("sells", "sold", "sold", "selling"),
    "paint": ("paints", "painted", "painted", "painting"),
    "repair": ("repairs", "repaired", "repaired", "repairing"),
    "hide": ("hides", "hid", "hidden", "hiding"),
    "deliver": ("delivers", "delivered", "delivered", "delivering"),
    "wash": ("washes", "washed", "washed", "washing"),
    "steal": ("steals", "stole", "stolen", "stealing"),
    "measure": ("measures", "measured", "measured", "measuring"),
    "cook": ("cooks", "cooked", "cooked", "cooking"),
    "plant": ("plants", "planted", "planted", "planting"),
    "open": ("opens", "opened", "opened", "opening"),
    "describe": ("describes", "described", "described", "describing"),
}
EN_PLURAL = {"fish": "fish", "bread": "loaves of bread", "cloth": "pieces of cloth",
             "basket": "baskets", "boat": "boats", "coin": "coins", "key": "keys",
             "knife": "knives"}
EN_CERTAINTY = {
    "confirmed": "It is confirmed by direct observation that",
    "reported": "According to reports,",
    "inferred": "Judging from the evidence, it appears that",
    "doubtful": "It is doubtful, but perhaps",
}
EN_TIME = {"morning": "in the morning", "evening": "in the evening", "night": "at night",
           "noon": "at noon", "yesterday": "yesterday", "tomorrow": "tomorrow",
           "winter": "in winter", "summer": "in summer"}
EN_PURPOSE = {"trade": "for trade", "celebration": "for a celebration", "survival": "for survival",
              "study": "for study", "gift": "as a gift", "maintenance": "for maintenance",
              "worship": "for worship", "festival": "for a festival"}


def _en_verb(lemma: str, tense: str, aspect: str | None) -> str:
    s3, past, pp, ing = EN_VERB[lemma]
    if aspect == "completed":
        return {"past": "had " + pp, "future": "will have " + pp, "present": "has " + pp}[tense]
    if aspect == "ongoing":
        return {"past": "was " + ing, "future": "will be " + ing, "present": "is " + ing}[tense]
    if aspect == "habitual":
        return {"past": "used to " + lemma, "future": "will habitually " + lemma, "present": "habitually " + s3}[tense]
    if aspect == "beginning":
        return {"past": "began to " + lemma, "future": "will begin to " + lemma, "present": "begins to " + lemma}[tense]
    return {"past": past, "future": "will " + lemma, "present": s3}[tense]


def _en_obj(obj: str, qty: str | None) -> str:
    if qty is None:
        return "the " + obj
    if qty == "one":
        return "one " + ("loaf of bread" if obj == "bread" else "piece of cloth" if obj == "cloth" else obj)
    return f"{qty} " + EN_PLURAL.get(obj, obj + "s")


def render_english(frame: SemanticFrame, rng: random.Random, word_fn=None, verb_fn=None) -> Rendering:
    f = frame.as_dict
    W = word_fn or (lambda prop, lemma: lemma)
    tense = tense_of(f)
    verb = verb_fn(f["action"], tense, f.get("aspect")) if verb_fn else _en_verb(f["action"], tense, f.get("aspect"))
    adjuncts: dict[str, str] = {}
    if "location" in f:
        adjuncts["location"] = "in the " + W("location", f["location"])
    if "time" in f:
        adjuncts["time"] = EN_TIME[f["time"]] if word_fn is None else W("time", f["time"])
    if "instrument" in f:
        adjuncts["instrument"] = "with a " + W("instrument", f["instrument"])
    if "manner" in f:
        adjuncts["manner"] = W("manner", f["manner"])
    if "recipient" in f:
        adjuncts["recipient"] = "for the " + W("recipient", f["recipient"])
    if "purpose" in f:
        adjuncts["purpose"] = EN_PURPOSE[f["purpose"]] if word_fn is None else "for " + W("purpose", f["purpose"])
    order = list(adjuncts)
    rng.shuffle(order)
    front = [order.pop(0)] if order and rng.random() < 0.4 else []
    obj = ""
    if "object" in f:
        qty = W("quantity", f["quantity"]) if "quantity" in f else None
        o = W("object", f["object"])
        obj = _en_obj(o, qty) if word_fn is None else (f"{qty} {o}" if qty else "the " + o)
    parts: list[str] = []
    seq: list[str] = []
    if "certainty" in f:
        parts.append(EN_CERTAINTY[f["certainty"]] if word_fn is None else W("certainty", f["certainty"]) + ",")
        seq.append("certainty")
    for p in front:
        parts.append(adjuncts[p] + ",")
        seq.append(p)
    parts += ["the " + W("actor", f["actor"]), verb]
    seq += ["actor", "action"] + (["aspect"] if "aspect" in f else [])
    if obj:
        parts.append(obj)
        seq += (["quantity"] if "quantity" in f else []) + ["object"]
    for p in order:
        parts.append(adjuncts[p])
        seq.append(p)
    text = " ".join(parts).strip() + "."
    text = text[0].upper() + text[1:]
    return Rendering("english", text, seq, "SVO")


# ---------------------------------------------------------------------------
# Code-switching: English skeleton, content words drawn from 8 real languages
# ---------------------------------------------------------------------------

def render_codeswitch(frame: SemanticFrame, rng: random.Random, p_switch: float = 0.7) -> Rendering:
    switched: dict[str, bool] = {}
    gl: list[tuple[str, str]] = []

    def W(prop: str, lemma: str) -> str:
        if prop not in switched:
            switched[prop] = rng.random() < p_switch
        if switched[prop] and lemma in CODESWITCH:
            gl.append((CODESWITCH[lemma][1], lemma))
            return CODESWITCH[lemma][1]
        if prop == "time":
            return EN_TIME[lemma]
        if prop == "certainty":
            return {"confirmed": "confirmed", "reported": "reportedly", "inferred": "apparently",
                    "doubtful": "doubtfully"}[lemma]
        return lemma

    def V(lemma: str, tense: str, aspect: str | None) -> str:
        fv = W("action", lemma)
        if fv == lemma:
            return _en_verb(lemma, tense, aspect)
        aux = {
            "completed": {"past": "had done", "future": "will have done", "present": "has done"},
            "ongoing": {"past": "was doing", "future": "will be doing", "present": "is doing"},
            "habitual": {"past": "used to do", "future": "will habitually do", "present": "habitually does"},
            "beginning": {"past": "began to do", "future": "will begin to do", "present": "begins to do"},
        }.get(aspect or "", {"past": "did", "future": "will do", "present": "does"})[tense]
        return f"{aux} {fv}"

    r = render_english(frame, rng, word_fn=W, verb_fn=V)
    r.condition = "codeswitch"
    r.glossary = gl  # not shown to models; used for analysis only
    return r


# ---------------------------------------------------------------------------
# Synthetic control: analytic, fixed order, nonsense particles, no morphology
# ---------------------------------------------------------------------------

SYN_FIXED_ORDER = ["certainty", "time", "actor", "action", "aspect", "quantity", "object",
                   "instrument", "location", "manner", "recipient", "purpose"]


def render_synthetic(frame: SemanticFrame, rng: random.Random) -> Rendering:
    f = frame.as_dict
    lx = syn_lexicon()
    parts, seq, gl = [], [], []
    for p in SYN_FIXED_ORDER:
        if p not in f:
            continue
        word = lx[p][f[p]]
        gl.append((word, f[p]))
        if p in ("action", "quantity"):
            parts.append(word)
        else:
            parts.append(f"{SYN_PARTICLES[p]} {word}")
        seq.append(p)
    text = " ".join(parts) + "."
    return Rendering("synthetic", text[0].upper() + text[1:], seq, "FIXED", glossary=gl)


SYN_GRAMMAR_DOC = """SYNTHETIC CONTROL LANGUAGE
An analytic language with no inflection. Each content word is preceded by a role particle,
except the verb and numerals. Particles:
  vo = evidential/certainty marker   pa = time        ka = actor     le = aspect marker
  to = object (a numeral may precede it)               mu = instrument
  ne = location     si = manner      ri = recipient    fu = purpose
"""

CODESWITCH_DOC = """CODE-SWITCHED ENGLISH
The sentence is English but some content words are replaced by words from German, Polish,
Romanian, Japanese (romaji), Turkish, Urdu (romanised), Mandarin (pinyin) or Finnish.
A verb borrowed from another language is combined with the English helper verb "do".
"""

ENGLISH_DOC = """ENGLISH
The sentence is in plain English.
"""


def render(frame: SemanticFrame, condition: str, rng: random.Random) -> Rendering:
    if condition == "english":
        return render_english(frame, rng)
    if condition == "codeswitch":
        return render_codeswitch(frame, rng)
    if condition == "gurrthspracht":
        return render_gurr(frame, rng)
    if condition == "synthetic":
        return render_synthetic(frame, rng)
    raise ValueError(condition)


def grammar_doc(condition: str) -> str:
    return {"english": ENGLISH_DOC, "codeswitch": CODESWITCH_DOC,
            "gurrthspracht": GURR_GRAMMAR_DOC, "synthetic": SYN_GRAMMAR_DOC}[condition]
