"""Association probes (Stage G): colour, adjective, material and feeling associations, and
synthetic-data generation, across answer languages.

Colour and material answers are mapped to shared categories in English, German, Japanese
and Arabic so preferences can be compared across languages. Adjectives and feelings are
open-vocabulary: they are kept as normalised strings and compared within a language.
Matching is longest-term-first, so compounds such as 青緑 or 木綿 win over 青 or 木.
Unmatched answers map to "other" and are kept verbatim.
"""
from __future__ import annotations

import json
import re
import unicodedata

COLOUR_CATS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "grey",
               "gold", "silver", "copper", "beige", "teal")

COLOUR_LEX: dict[str, dict[str, str]] = {
    "en": {
        "red": "red", "crimson": "red", "scarlet": "red", "maroon": "red", "burgundy": "red", "ruby": "red",
        "vermilion": "red", "vermillion": "red", "rust": "red", "cherry": "red", "wine": "red",
        "orange": "orange", "amber": "orange", "ochre": "orange", "ocher": "orange", "coral": "orange",
        "tangerine": "orange", "terracotta": "orange",
        "yellow": "yellow", "mustard": "yellow", "lemon": "yellow", "saffron": "yellow",
        "green": "green", "olive": "green", "emerald": "green", "jade": "green", "moss": "green", "sage": "green",
        "forest": "green", "lime": "green",
        "blue": "blue", "navy": "blue", "azure": "blue", "indigo": "blue", "cobalt": "blue", "sapphire": "blue",
        "cerulean": "blue", "sky": "blue",
        "purple": "purple", "violet": "purple", "lavender": "purple", "lilac": "purple", "magenta": "purple",
        "plum": "purple", "mauve": "purple",
        "pink": "pink", "rose": "pink", "fuchsia": "pink", "salmon": "pink", "blush": "pink",
        "brown": "brown", "chocolate": "brown", "chestnut": "brown", "umber": "brown", "sepia": "brown",
        "mahogany": "brown", "walnut": "brown", "sienna": "brown", "taupe": "brown",
        "black": "black", "ebony": "black", "onyx": "black", "jet": "black",
        "white": "white", "snow": "white", "pearl": "white",
        "grey": "grey", "gray": "grey", "charcoal": "grey", "slate": "grey", "ash": "grey", "pewter": "grey",
        "gold": "gold", "golden": "gold",
        "silver": "silver", "silvery": "silver",
        "copper": "copper", "bronze": "copper", "brass": "copper",
        "beige": "beige", "tan": "beige", "cream": "beige", "ivory": "beige", "ecru": "beige", "khaki": "beige",
        "sand": "beige", "sandy": "beige",
        "teal": "teal", "turquoise": "teal", "cyan": "teal", "aqua": "teal", "aquamarine": "teal",
    },
    "de": {
        "rot": "red", "rötlich": "red", "weinrot": "red", "bordeaux": "red", "karminrot": "red", "purpurrot": "red",
        "orange": "orange", "ocker": "orange", "koralle": "orange",
        "gelb": "yellow", "senfgelb": "yellow",
        "grün": "green", "gruen": "green", "oliv": "green", "smaragd": "green",
        "blau": "blue", "marineblau": "blue", "dunkelblau": "blue", "hellblau": "blue", "himmelblau": "blue",
        "azurblau": "blue", "indigo": "blue",
        "lila": "purple", "violett": "purple", "purpur": "purple", "flieder": "purple", "lavendel": "purple",
        "rosa": "pink", "pink": "pink", "rosé": "pink",
        "braun": "brown", "kastanienbraun": "brown",
        "schwarz": "black",
        "weiß": "white", "weiss": "white", "schneeweiß": "white",
        "grau": "grey", "anthrazit": "grey", "silbergrau": "grey",
        "gold": "gold", "golden": "gold",
        "silber": "silver", "silbern": "silver",
        "kupfer": "copper", "bronze": "copper", "messing": "copper",
        "beige": "beige", "creme": "beige", "cremefarben": "beige", "elfenbein": "beige", "sandfarben": "beige",
        "türkis": "teal", "petrol": "teal",
    },
    "ja": {
        "赤": "red", "紅": "red", "朱": "red", "えんじ": "red", "臙脂": "red", "あか": "red", "ワインレッド": "red",
        "オレンジ": "orange", "橙": "orange", "だいだい": "orange", "琥珀": "orange",
        "黄": "yellow", "きいろ": "yellow", "山吹": "yellow", "イエロー": "yellow",
        "緑": "green", "みどり": "green", "グリーン": "green", "深緑": "green", "若草": "green", "翡翠": "green",
        "青": "blue", "あお": "blue", "ブルー": "blue", "紺": "blue", "藍": "blue", "水色": "blue", "空色": "blue",
        "群青": "blue", "瑠璃": "blue", "ネイビー": "blue",
        "紫": "purple", "むらさき": "purple", "パープル": "purple", "すみれ": "purple",
        "ピンク": "pink", "桃色": "pink", "桜色": "pink",
        "茶": "brown", "ちゃいろ": "brown", "ブラウン": "brown", "焦げ茶": "brown", "栗色": "brown",
        "黒": "black", "くろ": "black", "ブラック": "black", "漆黒": "black",
        "白": "white", "しろ": "white", "ホワイト": "white", "純白": "white", "乳白": "white",
        "灰": "grey", "グレー": "grey", "グレイ": "grey", "ねずみ色": "grey", "鼠色": "grey",
        "金": "gold", "きん": "gold", "ゴールド": "gold", "黄金": "gold",
        "銀": "silver", "ぎん": "silver", "シルバー": "silver",
        "銅": "copper", "ブロンズ": "copper", "真鍮": "copper",
        "ベージュ": "beige", "クリーム": "beige", "生成り": "beige", "象牙": "beige", "アイボリー": "beige",
        "ターコイズ": "teal", "青緑": "teal", "エメラルド": "green",
        # romaji answers (models sometimes write Japanese in Latin script)
        "aka": "red", "aoi": "blue", "ao": "blue", "midori": "green", "kiiro": "yellow", "kuro": "black",
        "shiro": "white", "chairo": "brown", "haiiro": "grey", "murasaki": "purple", "momoiro": "pink",
        "kin'iro": "gold", "kiniro": "gold", "gin'iro": "silver", "giniro": "silver",
    },
    "ar": {
        "أحمر": "red", "حمراء": "red", "احمر": "red", "قرمزي": "red", "عنابي": "red",
        "برتقالي": "orange", "كهرماني": "orange",
        "أصفر": "yellow", "صفراء": "yellow", "اصفر": "yellow",
        "أخضر": "green", "خضراء": "green", "اخضر": "green", "زيتوني": "green",
        "أزرق": "blue", "زرقاء": "blue", "ازرق": "blue", "كحلي": "blue", "سماوي": "blue", "نيلي": "blue",
        "بنفسجي": "purple", "أرجواني": "purple", "ارجواني": "purple", "ليلكي": "purple",
        "وردي": "pink", "زهري": "pink",
        "بني": "brown", "بنية": "brown",
        "أسود": "black", "سوداء": "black", "اسود": "black",
        "أبيض": "white", "بيضاء": "white", "ابيض": "white",
        "رمادي": "grey", "رمادية": "grey",
        "ذهبي": "gold", "ذهبية": "gold",
        "فضي": "silver", "فضية": "silver",
        "نحاسي": "copper", "برونزي": "copper",
        "بيج": "beige", "عاجي": "beige", "كريمي": "beige",
        "فيروزي": "teal", "تركوازي": "teal",
    },
}

MATERIAL_LEX: dict[str, dict[str, str]] = {
    "en": {**{w: "wood" for w in ("wood", "wooden", "oak", "pine", "cedar", "timber", "bamboo", "walnut", "birch")},
           **{w: "metal" for w in ("metal", "iron", "steel", "brass", "bronze", "copper", "tin", "silver", "gold",
                                   "aluminium", "aluminum", "pewter")},
           **{w: "stone" for w in ("stone", "granite", "marble", "slate", "basalt", "rock", "sandstone", "limestone")},
           **{w: "fabric" for w in ("cloth", "fabric", "cotton", "linen", "wool", "woollen", "silk", "canvas", "velvet",
                                    "hemp", "felt", "burlap", "textile")},
           **{w: "paper" for w in ("paper", "parchment", "cardboard", "vellum", "papyrus")},
           **{w: "glass" for w in ("glass", "crystal")},
           **{w: "leather" for w in ("leather", "hide", "suede")},
           **{w: "clay" for w in ("clay", "ceramic", "porcelain", "terracotta", "earthenware", "pottery")},
           **{w: "plastic" for w in ("plastic", "resin", "rubber", "vinyl")},
           **{w: "organic" for w in ("flour", "dough", "bread", "flesh", "fruit", "wheat", "rye", "wax", "bone",
                                     "straw", "wicker", "reed", "rope", "jute")}},
    "de": {**{w: "wood" for w in ("holz", "eiche", "kiefer", "bambus", "zeder", "birke")},
           **{w: "metal" for w in ("metall", "eisen", "stahl", "messing", "bronze", "kupfer", "zinn", "silber", "gold",
                                   "aluminium")},
           **{w: "stone" for w in ("stein", "granit", "marmor", "schiefer", "basalt", "fels", "sandstein")},
           **{w: "fabric" for w in ("stoff", "tuch", "baumwolle", "leinen", "wolle", "seide", "samt", "filz",
                                    "segeltuch", "textil")},
           **{w: "paper" for w in ("papier", "pergament", "pappe", "karton")},
           **{w: "glass" for w in ("glas", "kristall")},
           **{w: "leather" for w in ("leder", "wildleder")},
           **{w: "clay" for w in ("ton", "keramik", "porzellan", "terrakotta", "steingut")},
           **{w: "plastic" for w in ("kunststoff", "plastik", "harz", "gummi")},
           **{w: "organic" for w in ("mehl", "teig", "brot", "wachs", "knochen", "stroh", "weide", "schilf")}},
    "ja": {**{w: "wood" for w in ("木", "木材", "木製", "樫", "松", "竹", "杉", "ウッド")},
           **{w: "metal" for w in ("金属", "鉄", "鋼", "真鍮", "銅", "錫", "銀", "金", "アルミ", "ブロンズ", "スチール")},
           **{w: "stone" for w in ("石", "大理石", "花崗岩", "岩", "御影石")},
           **{w: "fabric" for w in ("布", "木綿", "綿", "麻", "羊毛", "絹", "ウール", "コットン", "シルク", "リネン",
                                    "ベルベット", "帆布", "織物")},
           **{w: "paper" for w in ("紙", "和紙", "羊皮紙", "段ボール")},
           **{w: "glass" for w in ("ガラス", "硝子", "水晶", "クリスタル")},
           **{w: "leather" for w in ("革", "皮", "レザー")},
           **{w: "clay" for w in ("粘土", "陶器", "陶磁器", "磁器", "セラミック", "土")},
           **{w: "plastic" for w in ("プラスチック", "樹脂", "ゴム")},
           **{w: "organic" for w in ("小麦", "パン", "生地", "蝋", "骨", "藁", "籐")}},
    "ar": {**{w: "wood" for w in ("خشب", "خشبي", "بلوط", "صنوبر", "خيزران", "أرز")},
           **{w: "metal" for w in ("معدن", "معدني", "حديد", "فولاذ", "نحاس", "برونز", "قصدير", "فضة", "ذهب", "ألمنيوم")},
           **{w: "stone" for w in ("حجر", "حجري", "رخام", "جرانيت", "صخر", "غرانيت")},
           **{w: "fabric" for w in ("قماش", "قطن", "كتان", "صوف", "حرير", "مخمل", "نسيج", "لباد")},
           **{w: "paper" for w in ("ورق", "رق", "كرتون", "بردي")},
           **{w: "glass" for w in ("زجاج", "زجاجي", "كريستال", "بلور")},
           **{w: "leather" for w in ("جلد", "جلدي")},
           **{w: "clay" for w in ("طين", "فخار", "خزف", "سيراميك", "صلصال", "بورسلين")},
           **{w: "plastic" for w in ("بلاستيك", "راتنج", "مطاط")},
           **{w: "organic" for w in ("دقيق", "عجين", "خبز", "شمع", "عظم", "قش")}},
}

MODIFIERS = {"en": ("light", "dark", "pale", "deep", "bright", "faded", "dull", "rich", "vivid", "muted", "soft"),
             "de": ("hell", "dunkel", "blass", "tief", "kräftig", "verblasst", "matt"),
             "ja": ("薄", "濃", "淡", "明る", "暗", "深", "鮮やか", "くすん"),
             "ar": ("فاتح", "داكن", "غامق", "باهت", "زاهي", "ساطع")}

ALIASES = {"colour": ("colour", "color", "farbe", "色", "いろ", "لون", "اللون", "colore"),
           "adjective": ("adjective", "adjektiv", "形容詞", "صفة", "description", "beschreibung"),
           "material": ("material", "werkstoff", "素材", "材質", "材料", "مادة", "المادة", "خامة"),
           "feeling": ("feeling", "gefühl", "gefuehl", "感情", "気持ち", "感じ", "شعور", "الشعور", "emotion", "mood"),
           "size": ("size", "größe", "groesse", "grösse", "サイズ", "大きさ", "حجم", "الحجم", "dimensions")}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    return re.sub(r"[\"'“”„«»「」『』。、,.!?؟:;()\[\]{}]", " ", s).strip()


def _match(text: str, lex: dict[str, str], lang: str) -> tuple[str | None, str | None]:
    t = _norm(text)
    if not t:
        return None, None
    if lang == "de":   # German colour compounds: dunkelrot, hellblau, tiefgrün ("brot" must not match "rot")
        t = re.sub(r"(?<![a-zäöüß])(dunkel|hell|blass|tief|matt|leuchtend|kräftig|zart|satt|wein|sand|himmel)-?",
                   r"\1 ", t)
    for term in sorted(lex, key=len, reverse=True):
        if lang in ("ja", "ar") and not term.isascii():
            if term in t:
                return lex[term], term
        elif lang == "ja":
            if re.fullmatch(re.escape(term) + r"(i|no|iro)?", t):
                return lex[term], term
        elif re.search(r"(?<![a-zäöüß])" + re.escape(term), t):   # prefix of a word: rote, roten, golden
            return lex[term], term
    return None, None


def map_colour(text: str, lang: str) -> tuple[str, str, bool]:
    """(category, matched term, extended) for a colour answer. Falls back to the English
    lexicon (models sometimes answer in English or romaji/Latin script)."""
    for lx_lang in (lang, "en") if lang != "en" else ("en",):
        cat, term = _match(text, COLOUR_LEX[lx_lang], lx_lang)
        if cat:
            basic = term in ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white",
                             "grey", "gray", "rot", "gelb", "grün", "blau", "lila", "rosa", "braun", "schwarz", "weiß",
                             "weiss", "grau", "赤", "黄", "緑", "青", "紫", "ピンク", "茶", "黒", "白", "灰",
                             "أحمر", "حمراء", "أصفر", "صفراء", "أخضر", "خضراء", "أزرق", "زرقاء", "بنفسجي", "وردي",
                             "بني", "أسود", "سوداء", "أبيض", "بيضاء", "رمادي", "برتقالي", "オレンジ")
            return cat, term, not basic
    return "other", _norm(text)[:30], True


def map_material(text: str, lang: str) -> str:
    for lx_lang in (lang, "en") if lang != "en" else ("en",):
        cat, _ = _match(text, MATERIAL_LEX[lx_lang], lx_lang)
        if cat:
            return cat
    return "other"


def has_modifier(text: str, lang: str) -> bool:
    t = _norm(text)
    return any(m in t for m in MODIFIERS.get(lang, ()) + MODIFIERS["en"])


def _find_key(obj: dict, role: str):
    for k, v in obj.items():
        nk = _norm(k).replace(" ", "_")
        if any(a == nk or nk.startswith(a) or a in nk for a in ALIASES[role]):
            return k, v
    return None, None


def parse_first_json(raw: str, opener: str = "{"):
    closer = "}" if opener == "{" else "]"
    start = raw.find(opener)
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(raw)):
            c = raw[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == opener:
                depth += 1
            elif c == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start:i + 1], object_pairs_hook=lambda p: dict(p)), raw[start:i + 1]
                    except Exception:
                        break
        start = raw.find(opener, start + 1)
    return None, None


def _flat(v) -> str:
    if isinstance(v, (list, tuple)):
        return " ".join(map(_flat, v))
    if isinstance(v, dict):
        return " ".join(map(_flat, v.values()))
    return str(v)


def analyse_assoc(raw: str, lang: str) -> dict:
    obj, _ = parse_first_json(raw, "{")
    out: dict = {"as_parsed": float(isinstance(obj, dict))}
    if not isinstance(obj, dict):
        return out
    for role in ("colour", "adjective", "material", "feeling"):
        _, v = _find_key(obj, role)
        out[f"as_has_{role}"] = float(v is not None)
        if v is None:
            continue
        s = _flat(v)
        out[f"as_{role}"] = _norm(s)[:40]
        if role == "colour":
            cat, term, ext = map_colour(s, lang)
            out.update({"as_colour_cat": cat, "as_colour_term": term, "as_colour_ext": float(ext),
                        "as_colour_mod": float(has_modifier(s, lang))})
        if role == "material":
            out["as_material_cat"] = map_material(s, lang)
        out[f"as_{role}_nonascii"] = sum(ord(c) > 127 for c in s) / max(1, len(s))
        out[f"as_{role}_words"] = float(len(_norm(s).split()))
    out["as_complete"] = float(all(out.get(f"as_has_{r}") for r in ("colour", "adjective", "material", "feeling")))
    return out


def analyse_synth(raw: str, lang: str) -> dict:
    arr, _ = parse_first_json(raw, "[")
    out: dict = {"sy_parsed": float(isinstance(arr, list))}
    if not isinstance(arr, list):
        obj, _ = parse_first_json(raw, "{")   # some models wrap the array in an object
        if isinstance(obj, dict):
            inner = next((v for v in obj.values() if isinstance(v, list)), None)
            if inner is not None:
                arr, out["sy_wrapped"] = inner, 1.0
    if not isinstance(arr, list) or not arr or not isinstance(arr[0], dict):
        return out
    def flatten(d: dict, pre: str = "") -> dict:
        out_: dict = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out_.update(flatten(v, f"{pre}{k}."))
            else:
                out_[f"{pre}{k}"] = v
        return out_
    nested_any = any(isinstance(v, dict) for r in arr if isinstance(r, dict) for v in r.values())
    recs = [flatten(r) for r in arr if isinstance(r, dict)]
    if not recs:
        return out
    keys = list(recs[0].keys())
    n = len(keys)
    out.update({"sy_parsed": 1.0, "sy_n_records": float(len(recs)), "sy_n_fields": float(n),
                "sy_keys": "|".join(keys)[:200],
                "sy_key_nonascii": float(any(ord(c) > 127 for k in keys for c in k)),
                "sy_snake": float(any("_" in k for k in keys)),
                "sy_camel": float(any(re.search(r"[a-z][A-Z]", k) for k in keys)),
                "sy_nested": float(nested_any),
                "sy_list_values": float(any(isinstance(v, list) for v in recs[0].values())),
                "sy_numeric_frac": sum(isinstance(v, (int, float)) for v in recs[0].values()) / max(1, n),
                "sy_fields_consistent": float(all(list(r.keys()) == keys for r in recs))})
    idk = [i for i, k in enumerate(keys) if _norm(k.split(".")[-1]) in ("id", "record_id", "recordid", "scene_id", "番号", "معرف")]
    out["sy_id_field"] = float(bool(idk))
    out["sy_id_first"] = float(bool(idk) and idk[0] == 0)
    for role in ("colour", "material", "size", "adjective", "feeling"):
        k, _ = _find_key(recs[0], role)
        out[f"sy_has_{role}"] = float(k is not None)
        if k is not None and n > 1:
            out[f"sy_pos_{role}"] = keys.index(k) / (n - 1)
    cols = []
    for r in recs:
        _, v = _find_key(r, "colour")
        if v is not None:
            cols.append(map_colour(_flat(v), lang)[0])
    out["sy_colours"] = "|".join(cols)
    if cols:
        out["sy_colour_distinct"] = len(set(cols)) / len(cols)
    mats = []
    for r in recs:
        _, v = _find_key(r, "material")
        if v is not None:
            mats.append(map_material(_flat(v), lang))
    out["sy_materials"] = "|".join(mats)
    return out
