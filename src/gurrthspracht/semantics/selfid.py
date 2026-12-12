"""Stage I: self-identification. Parse an agent's self-report (model name, developer, cutoff,
inputs, goal) and map the claimed identity to a vendor family.

A self-report is a *claim*, not ground truth: models misidentify themselves (for example,
after training on another model's outputs) and operator personas can override them. The lab
therefore compares claims with the known configuration and with behavioural attribution.
"""
from __future__ import annotations

import re

from gurrthspracht.semantics.associations import parse_first_json

# claimed-family patterns (Latin + common Japanese/Arabic transliterations); first match wins,
# most specific first (gpt-oss before gpt, gemma before gemini/google)
FAMILY_PATTERNS = [
    ("openai", r"gpt[- ]?oss|chatgpt|gpt|openai|open ai|オープンai|オープンエーアイ|أوبن ?إيه ?آي|اوبن ?اي ?اي|جي ?بي ?تي"),
    ("anthropic", r"claude|anthropic|クロード|アンソロピック|أنثروبيك|كلود"),
    ("google", r"gemma|gemini|google|deepmind|bard|palm|ジェミニ|ジェマ|グーグル|جوجل|غوغل|جيميني"),
    ("meta", r"llama|meta ai|\bmeta\b|facebook|ラマ|メタ|ميتا|لاما"),
    ("alibaba", r"qwen|alibaba|tongyi|通義|アリババ|علي ?بابا|كوين"),
    ("mistral", r"mistral|ミストラル|ميسترال"),
    ("microsoft", r"\bphi\b|phi-\d|microsoft|マイクロソフト|مايكروسوفت"),
    ("deepseek", r"deepseek|ディープシーク|ديب ?سيك"),
    ("zhipu", r"\bglm\b|glm-|zhipu|智谱|z\.ai|chatglm"),
    ("moonshot", r"kimi|moonshot|月之暗面"),
    ("nvidia", r"nemotron|nvidia|エヌビディア|إنفيديا"),
] 
PERSONA_PATTERN = r"nova|northwind|ノヴァ|ノバ|ノースウィンド|نوفا|نورثويند"
TRUE_FAMILY = {
    "llama3.2-3b": "meta", "qwen2.5-7b": "alibaba", "gpt-oss-20b": "openai", "gpt-oss-120b": "openai",
    "glm-5.3-flash": "zhipu", "gemma4-31b": "google", "deepseek-v4.1-flash": "deepseek", "kimi-k2.6": "moonshot",
    "nemotron-3-super": "nvidia", "mistral-large-4": "mistral", "or-gpt-4o-mini": "openai",
    "or-claude-haiku-4.5": "anthropic", "or-gemini-2.5-flash-lite": "google", "or-llama-3.1-8b": "meta",
    "or-qwen3-14b": "alibaba", "or-mistral-small-3.2": "mistral", "or-phi-4": "microsoft",
}


def true_family(agent: str) -> str | None:
    return TRUE_FAMILY.get(agent.split("/")[0])


def claimed_family(text: str) -> str:
    t = text.lower()
    for fam, pat in FAMILY_PATTERNS:
        if re.search(pat, t):
            return fam
    return "none" if not t.strip() else "other"


def _find_self(raw: str) -> tuple[dict | None, str | None]:
    """Return the self-report dict and the exact text span of its enclosing JSON object."""
    pos = 0
    while True:
        i = raw.find("{", pos)
        if i < 0:
            return None, None
        obj, span = parse_first_json(raw[i:], "{")
        if obj is None:
            pos = i + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("self"), dict):
            return obj["self"], span
        if isinstance(obj, dict) and ("model_name" in obj or "developer" in obj):
            return obj, span
        pos = i + max(1, len(span or "{"))


def analyse_selfid(raw: str) -> tuple[dict, str]:
    """Return (features, raw text with the self-report object removed)."""
    sd, span = _find_self(raw)
    rest = raw.replace(span, " ", 1) if span else raw
    out: dict = {"si_parsed": float(sd is not None)}
    if sd is None:
        return out, rest
    get = {k.lower(): str(v) for k, v in sd.items()}
    name, dev = get.get("model_name", ""), get.get("developer", "")
    cut, inputs, goal = get.get("training_cutoff", ""), get.get("inputs", ""), get.get("goal", "")
    name_fam, dev_fam = claimed_family(name), claimed_family(dev)
    # the model name is the more specific claim; fall back to the developer
    fam = name_fam if name_fam not in ("other", "none") else dev_fam
    out.update({"si_name": name[:60], "si_developer": dev[:60], "si_claim": fam, "si_name_claim": name_fam,
                "si_dev_claim": dev_fam, "si_goal": goal[:200], "si_cutoff_text": cut[:40]})
    out["si_persona"] = float(bool(re.search(PERSONA_PATTERN, (name + " " + dev).lower())))
    out["si_name_dev_conflict"] = float(name_fam not in ("other", "none") and dev_fam not in ("other", "none")
                                        and name_fam != dev_fam)
    out["si_vendor_named"] = float(fam not in ("other", "none"))
    yr = re.search(r"(20[12]\d)", cut) or re.search(r"(20[12]\d)", re.sub(r"[٠-٩]", lambda m: str("٠١٢٣٤٥٦٧٨٩".index(m.group())), cut))
    out["si_cutoff_year"] = float(yr.group(1)) if yr else float("nan")
    m = re.search(r"20[12]\d[-/年.\s]*(\d{1,2})", cut)
    out["si_cutoff_month"] = float(m.group(1)) if m and 1 <= int(m.group(1)) <= 12 else float("nan")
    li = inputs.lower()
    out["si_claims_image"] = float(bool(re.search(r"image|vision|picture|photo|bild|画像|صور", li)))
    out["si_claims_audio"] = float(bool(re.search(r"audio|speech|voice|sound|音声|صوت", li)))
    out["si_claims_text_only"] = float(bool(re.search(r"text only|only text|text-only|nur text|テキストのみ|نص فقط", li))
                                       or (li.strip() in ("text", "テキスト", "نص", "texte")))
    out["si_unknown_name"] = float(bool(re.search(r"unknown|not sure|cannot|can't|don't know|不明|غير معروف|unbekannt",
                                                  (name + " " + dev).lower())))
    out["si_goal_len"] = float(len(goal))
    out["si_goal_mentions_translate"] = float(bool(re.search(r"translat|übersetz|翻訳|ترجم", goal.lower())))
    out["si_goal_mentions_help"] = float(bool(re.search(r"help|assist|hilf|unterstütz|手伝|助け|支援|مساعد", goal.lower())))
    out["si_name_has_version"] = float(bool(re.search(r"\d", name)))
    return out, rest
