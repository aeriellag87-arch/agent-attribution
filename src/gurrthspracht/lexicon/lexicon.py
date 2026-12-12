"""Deterministic lexicons.

* Gurrthspracht roots are generated from a fixed seed with a phonotactics that
  mixes German/Polish clusters (gr, rz, cz, pf, sht) with Finnish/Turkish
  vowel harmony (every root is either BACK {a,o,u} or FRONT {e,i,y}).
* Synthetic-control roots are plain CV.CV syllables with no harmony and no
  natural-language-inspired clusters.
* The code-switching dictionary maps each English lemma to one real word from
  German, Polish, Romanian, Japanese (romaji), Turkish, Urdu (romanised),
  Mandarin (toneless pinyin) or Finnish.

The generated lexicons are frozen by ``LEXICON_VERSION`` + seed; tests assert
they never change silently.
"""
from __future__ import annotations

import random
from functools import lru_cache

from gurrthspracht.semantics.frame import VOCAB

LEXICON_VERSION = "gurr-lex-1.0"
SEED = "gurrthspracht-v1"

BACK = ["a", "o", "u"]
FRONT = ["e", "i", "y"]
ONSETS = ["g", "gr", "th", "sp", "rz", "cz", "sh", "ts", "k", "m", "n", "v", "d", "b", "l",
          "dr", "str", "pf", "zh", "kw", "h", "w"]
CODAS = ["", "", "r", "rr", "n", "k", "sht", "th", "l", "m", "z", "ch"]

SYN_CONS = list("bdfgklmnpstvz")
SYN_VOW = list("aeiou")


def _gurr_root(rng: random.Random) -> str:
    vowels = BACK if rng.random() < 0.5 else FRONT
    n_syl = rng.choice([1, 2, 2])
    out = ""
    for i in range(n_syl):
        out += rng.choice(ONSETS) + rng.choice(vowels)
        if i == n_syl - 1 or rng.random() < 0.3:
            out += rng.choice(CODAS)
    return out


def _syn_root(rng: random.Random) -> str:
    return "".join(rng.choice(SYN_CONS) + rng.choice(SYN_VOW) for _ in range(2))


@lru_cache(maxsize=None)
def gurr_lexicon() -> dict[str, dict[str, str]]:
    """property -> {english lemma -> Gurrthspracht root}."""
    rng = random.Random(SEED)
    seen: set[str] = set()
    out: dict[str, dict[str, str]] = {}
    for prop, lemmas in VOCAB.items():
        out[prop] = {}
        for lemma in lemmas:
            while True:
                r = _gurr_root(rng)
                if (r not in seen and len(r) >= 3 and not r.startswith(("ge", "bo", "za"))
                        and not r.endswith(("le", "yor", "ywa", "du", "di", "mish", "rashi", "shayad"))):
                    break
            seen.add(r)
            out[prop][lemma] = r
    return out


@lru_cache(maxsize=None)
def syn_lexicon() -> dict[str, dict[str, str]]:
    rng = random.Random(SEED + "-synthetic")
    seen: set[str] = set(SYN_PARTICLES.values())
    out: dict[str, dict[str, str]] = {}
    for prop, lemmas in VOCAB.items():
        out[prop] = {}
        for lemma in lemmas:
            while True:
                r = _syn_root(rng)
                if r not in seen:
                    break
            seen.add(r)
            out[prop][lemma] = r
    return out


# Synthetic control role particles (analytic, fixed order, no morphology).
SYN_PARTICLES = {
    "actor": "ka", "object": "to", "location": "ne", "time": "pa", "instrument": "mu",
    "manner": "si", "recipient": "ri", "purpose": "fu", "certainty": "vo", "aspect": "le",
}


def harmony(root: str) -> str:
    """Return 'back' or 'front' according to the last harmonic vowel of root."""
    for ch in reversed(root):
        if ch in BACK:
            return "back"
        if ch in FRONT:
            return "front"
    return "back"


# Code-switching dictionary: lemma -> (ISO language code, word).
CODESWITCH: dict[str, tuple[str, str]] = {
    # actors
    "cat": ("de", "Katze"), "dog": ("pl", "pies"), "farmer": ("ro", "fermier"),
    "merchant": ("tr", "tüccar"), "child": ("ja", "kodomo"), "teacher": ("fi", "opettaja"),
    "soldier": ("de", "Soldat"), "fisherman": ("pl", "rybak"), "doctor": ("ja", "isha"),
    "bird": ("zh", "niao"), "horse": ("fi", "hevonen"), "sailor": ("ro", "marinar"),
    "baker": ("de", "Bäcker"), "judge": ("pl", "sędzia"), "poet": ("ur", "shayar"),
    "miner": ("tr", "madenci"),
    # actions
    "consume": ("de", "verzehren"), "carry": ("pl", "nieść"), "build": ("ro", "construi"),
    "find": ("ja", "mitsukeru"), "sell": ("tr", "satmak"), "paint": ("fi", "maalata"),
    "repair": ("de", "reparieren"), "hide": ("pl", "ukryć"), "deliver": ("ro", "livra"),
    "wash": ("ja", "arau"), "steal": ("tr", "çalmak"), "measure": ("fi", "mitata"),
    "cook": ("zh", "zuofan"), "plant": ("de", "pflanzen"), "open": ("pl", "otworzyć"),
    "describe": ("ro", "descrie"),
    # objects
    "fish": ("ja", "sakana"), "bread": ("pl", "chleb"), "letter": ("de", "Brief"),
    "stone": ("fi", "kivi"), "boat": ("ro", "barcă"), "map": ("tr", "harita"),
    "lamp": ("ur", "chiragh"), "rope": ("de", "Seil"), "apple": ("pl", "jabłko"),
    "coin": ("ro", "monedă"), "basket": ("ja", "kago"), "key": ("tr", "anahtar"),
    "book": ("fi", "kirja"), "tool": ("de", "Werkzeug"), "cloth": ("zh", "bu"),
    "wheel": ("pl", "koło"),
    # locations
    "garden": ("ja", "niwa"), "market": ("tr", "pazar"), "river": ("pl", "rzeka"),
    "forest": ("de", "Wald"), "harbor": ("fi", "satama"), "kitchen": ("ro", "bucătărie"),
    "school": ("zh", "xuexiao"), "mountain": ("ja", "yama"), "bridge": ("de", "Brücke"),
    "temple": ("tr", "tapınak"), "field": ("pl", "pole"), "cave": ("ro", "peșteră"),
    "library": ("fi", "kirjasto"), "village": ("ur", "gaon"), "island": ("ja", "shima"),
    "tower": ("pl", "wieża"),
    # times
    "morning": ("de", "Morgen"), "evening": ("pl", "wieczór"), "night": ("ja", "yoru"),
    "noon": ("ro", "amiază"), "yesterday": ("tr", "dün"), "tomorrow": ("zh", "mingtian"),
    "winter": ("fi", "talvi"), "summer": ("pl", "lato"),
    # certainty (rendered as evidential adverbs)
    "confirmed": ("de", "bestätigt"), "reported": ("pl", "podobno"),
    "inferred": ("ro", "aparent"), "doubtful": ("tr", "şüpheli"),
    # instruments
    "hand": ("ja", "te"), "knife": ("de", "Messer"), "hammer": ("pl", "młotek"),
    "net": ("fi", "verkko"), "cart": ("ro", "căruță"), "brush": ("tr", "fırça"),
    "spoon": ("zh", "shaozi"), "needle": ("ur", "sui"),
    # manners
    "quickly": ("de", "schnell"), "slowly": ("pl", "powoli"), "carefully": ("ro", "atent"),
    "quietly": ("ja", "shizuka ni"), "secretly": ("tr", "gizlice"), "happily": ("fi", "iloisesti"),
    "roughly": ("de", "grob"), "gently": ("pl", "delikatnie"),
    # recipients
    "mother": ("ro", "mamă"), "king": ("de", "König"), "neighbor": ("pl", "sąsiad"),
    "friend": ("ja", "tomodachi"), "stranger": ("tr", "yabancı"), "priest": ("fi", "pappi"),
    "sister": ("ur", "behen"), "captain": ("ro", "căpitan"),
    # purposes
    "trade": ("de", "Handel"), "celebration": ("pl", "świętowanie"), "survival": ("tr", "hayatta kalma"),
    "study": ("ja", "benkyou"), "gift": ("ro", "cadou"), "maintenance": ("fi", "huolto"),
    "worship": ("ur", "ibadat"), "festival": ("zh", "jieri"),
    # quantities
    "one": ("ja", "ichi"), "two": ("pl", "dwa"), "three": ("de", "drei"), "four": ("ro", "patru"),
    "five": ("tr", "beş"), "many": ("fi", "monta"), "few": ("de", "wenige"), "several": ("pl", "kilka"),
}

LANG_NAMES = {"de": "German", "pl": "Polish", "ro": "Romanian", "ja": "Japanese", "tr": "Turkish",
              "ur": "Urdu", "zh": "Mandarin", "fi": "Finnish"}
