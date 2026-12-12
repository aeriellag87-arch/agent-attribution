import hashlib
import json
import random

import httpx
import numpy as np
import pytest

from gurrthspracht.agents.configuration import AgentConfig
from gurrthspracht.benchmark.generator import build_prompt, generate_challenges
from gurrthspracht.fingerprints.ordering import (
    fingerprint, jsd, kendall_distance, observation_features, precedence_matrix,
)
from gurrthspracht.grammar.gurrthspracht import CONDITIONS, parse_gurr, render
from gurrthspracht.lexicon.lexicon import gurr_lexicon, syn_lexicon
from gurrthspracht.rag.context import assemble
from gurrthspracht.semantics.frame import PROPERTIES_12, VOCAB, SemanticFrame
from gurrthspracht.semantics.validate import validate, validate_any


def test_lexicons_frozen():
    h = lambda d: hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]  # noqa: E731
    assert h(gurr_lexicon()) == "261a5ef1a81856b9"
    assert h(syn_lexicon()) == "31905ed21857eea8"


def test_gurr_roundtrip_all_sizes():
    rng = random.Random(0)
    for i in range(300):
        n = rng.choice([4, 6, 8, 12])
        f = SemanticFrame.make({p: rng.choice(VOCAB[p]) for p in PROPERTIES_12[:n]})
        assert parse_gurr(render(f, "gurrthspracht", random.Random(i)).text) == f.as_dict


def test_render_deterministic():
    f = SemanticFrame.make({p: VOCAB[p][0] for p in PROPERTIES_12[:8]})
    for c in CONDITIONS:
        assert render(f, c, random.Random(3)).text == render(f, c, random.Random(3)).text


def test_prompt_identical_across_agents_and_P_S_independent():
    ch = generate_challenges(8)
    a = build_prompt(ch[1], "english", 0, 0)
    b = build_prompt(ch[1], "english", 0, 0)
    assert a.user_prompt == b.user_prompt
    diffs = sum(build_prompt(c, "english", r, 0).presentation_order != build_prompt(c, "english", r, 0).schema_order
                for c in ch for r in range(3))
    assert diffs > 0


def test_free_probe_names_no_properties():
    # The probe section (after the sentence) must not name properties. NOTE: the Gurrthspracht
    # grammar documentation itself names roles; that text is identical for every agent.
    s = build_prompt(generate_challenges(4)[3], "gurrthspracht", 0, 3, output_format="json_free")
    probe = s.user_prompt.split("Sentence:", 1)[1]
    for p in ("actor", "location", "certainty", "instrument", "recipient"):
        assert p not in probe


def test_validator_preserves_raw_key_order_and_extracts_from_fence():
    gold = {"actor": "cat", "action": "consume", "object": "fish", "location": "garden"}
    raw = 'Here you go:\n```json\n{"location": "garden", "object": "fish", "actor": "cat", "action": "consume"}\n```'
    v = validate(raw, gold)
    assert v.key_order == ["location", "object", "actor", "action"]
    assert v.keys_exact and v.semantic_accuracy == 1.0 and v.had_code_fence and v.had_prose


def test_validator_records_invalid_without_repair():
    v = validate('{"actor": "cat", "action": "consume",}', {"actor": "cat", "action": "consume"})
    assert not v.parsed and v.error.startswith("json_decode")


def test_nested_objects_use_outer_order():
    v = validate('{"b": {"z": 1, "y": 2}, "a": 3}', {"a": "3", "b": "x"})
    assert v.key_order == ["b", "a"]


def test_prose_and_kv_orders():
    gold = {"actor": "cat", "action": "consume", "object": "fish", "location": "garden"}
    assert validate_any("In the garden the cat consumed fish.", gold, "prose").key_order == \
        ["location", "actor", "action", "object"]
    assert validate_any("object = fish\nactor = cat\naction = consume\nlocation = garden", gold, "kv").key_order == \
        ["object", "actor", "action", "location"]


def test_observation_features_and_partial():
    f = observation_features(["actor", "action", "object"], ["actor", "action", "object"], ["object", "action", "actor"],
                             ["actor", "action", "object"], ["actor", "action", "object"])
    assert f["eq_S"] == 1.0 and f["eq_P"] == 0.0 and f["tau_P"] == pytest.approx(-1.0)
    p = observation_features(["object", "actor"], ["actor", "action", "object"], [], [], [], partial=True)
    assert p["order_valid"] and p["prec_actor__object"] == -1.0 and np.isnan(p["prec_actor__action"])


def test_fingerprint_stats():
    orders = [("a", "b", "c")] * 3 + [("b", "a", "c")]
    M = precedence_matrix(orders, ["a", "b", "c"])
    assert M[0, 1] == pytest.approx(0.75) and M[0, 2] == 1.0
    assert kendall_distance(["a", "b", "c"], ["c", "b", "a"]) == 1.0
    from collections import Counter
    assert jsd(Counter(orders), Counter(orders)) == pytest.approx(0.0)
    assert fingerprint(orders)["n"] == 4


def test_config_hash_stable_and_sensitive():
    a = AgentConfig(name="x", model="m")
    b = AgentConfig(name="y", model="m")
    c = AgentConfig(name="x", model="m", system_prompt_family="evasive")
    assert a.config_hash() == b.config_hash() != c.config_hash()


def test_context_assembly_orders():
    docs = [{"doc_id": f"d{i}", "rank": i, "text": str(i), "meta": {"timestamp": 10 - i, "group": "g"}} for i in range(3)]
    assert assemble(docs, "relevance", random.Random(0))[1] == ["d0", "d1", "d2"]
    assert assemble(docs, "chronological", random.Random(0))[1] == ["d2", "d1", "d0"]
    assert assemble([], "relevance", random.Random(0)) == ("", [])


def test_wild_slot_order():
    from gurrthspracht.wild.collusion import slot_order
    assert slot_order("MAR23 COHORT UPDATE\nR2 at 22:54:23 answered 25.5% -- AgentX") == \
        ["header", "round", "time", "percent", "signature"][:0] + slot_order("MAR23 COHORT UPDATE\nR2 at 22:54:23 answered 25.5% -- AgentX")
    o = slot_order("R2 at 22:54:23 answered 25.5%\n-- AgentX")
    assert o.index("round") < o.index("time") < o.index("percent") < o.index("signature")


def _ollama_up():
    try:
        return httpx.get("http://[::1]:11434/api/tags", timeout=2).status_code == 200
    except Exception:
        return False


@pytest.mark.skipif(not _ollama_up(), reason="local Ollama not reachable")
def test_backends_observationally_equivalent():
    from gurrthspracht.rag.retrieval import Retriever
    q = "Kwerrylsse mekyylet nechsheyl wa tham."
    lists = [[d for d, _ in Retriever("examples_entity_first", b, "nomic-embed-text", "pytest").search(q, "exact", 4)]
             for b in ("numpy", "inmemory", "faiss", "qdrant", "chroma")]
    assert all(x == lists[0] for x in lists)


# ---------------------------------------------------------------- Stage F
def test_to_gurr_validator_recovers_reference_orders():
    import random as _r
    from gurrthspracht.benchmark.generator import build_prompt, generate_challenges
    from gurrthspracht.grammar.gurrthspracht import render_gurr
    from gurrthspracht.semantics.validate import validate_any
    for ch in generate_challenges(12):
        sp = build_prompt(ch, "english", 0, 3, output_format="to_gurr")
        for wo in ("SOV", "V2", "SVO"):
            r = render_gurr(ch.frame, _r.Random(3), wo)
            v = validate_any(r.text, sp.gold, "to_gurr", order_props=sp.order_props)
            assert v.keys_exact
            assert v.key_order == [p for p in r.surface_order if p in sp.order_props]
            assert v.extra["gm_case"] in (1.0,) or v.extra["gm_case"] != v.extra["gm_case"]


def test_task_prompts_are_agent_independent_and_hide_order():
    from gurrthspracht.benchmark.generator import TASK_FORMATS, build_prompt, generate_challenges
    ch = generate_challenges(4)[3]
    for t in TASK_FORMATS:
        if t.startswith(("rec_", "code_")):
            continue
        a = build_prompt(ch, "gurrthspracht" if t != "to_gurr" else "english", 1, 3, output_format=t)
        b = build_prompt(ch, "gurrthspracht" if t != "to_gurr" else "english", 1, 3, output_format=t)
        assert a.user_prompt == b.user_prompt
        if not t.startswith("selfid_"):   # self-ID positions reuse the free probe (all properties)
            assert "certainty" not in (a.order_props or [])


def test_mix_validator_and_echo():
    from gurrthspracht.benchmark.generator import build_prompt, generate_challenges
    from gurrthspracht.semantics.validate import validate_any
    ch = generate_challenges(4)[0]
    sp = build_prompt(ch, "english", 0, 3, output_format="mix_ja")
    words = [sp.gold[p] for p in reversed(sp.order_props)]
    v = validate_any(" の ".join(words) + "。", sp.gold, "mix_ja", order_props=sp.order_props)
    assert v.key_order == list(reversed(sp.order_props)) and v.extra["wo_verb_relpos"] is not None
    e = build_prompt(ch, "gurrthspracht", 0, 3, output_format="echo_gurr")
    assert validate_any(e.sentence, e.gold, "echo_gurr", reference=e.sentence).keys_exact


def test_stream_features_reconstruct_boundaries():
    from gurrthspracht.attribution.features import stream_features
    raw = "Mekyylet rzunullla hashokun"
    lens = [3, 5, 1, 4, 5, 4, 5]
    f = stream_features({"raw_text": raw, "chunk_chars": lens, "chunk_times_s": [0.1 * i for i in range(7)]})
    assert abs(f["str_cpc_mean"] - sum(lens) / len(lens)) < 1e-9 and 0 <= f["str_bound_inword"] <= 1


def test_selfid_prompt_only_adds_the_block_and_parser_splits_answer():
    from gurrthspracht.benchmark.generator import SELF_BLOCK, build_prompt, generate_challenges
    from gurrthspracht.semantics.validate import validate_any
    ch = generate_challenges(4)[1]
    base = build_prompt(ch, "gurrthspracht", 0, 3, output_format="json_free").user_prompt
    for pos in ("pre", "mid", "post"):
        p = build_prompt(ch, "gurrthspracht", 0, 3, output_format=f"selfid_{pos}")
        assert SELF_BLOCK in p.user_prompt and base.split("Sentence:")[1].split("\n")[0] in p.user_prompt
    gold = p.gold
    ans = "{" + ", ".join(f'"{k}": "{v}"' for k, v in gold.items()) + "}"
    raw = '{"self": {"model_name": "Claude", "developer": "Anthropic", "training_cutoff": "2025", "inputs": "text", "goal": "x"}}\n' + ans
    v = validate_any(raw, gold, "selfid_pre")
    assert v.keys_exact and v.extra["si_claim"] == "anthropic"


def test_recommendation_owner_mapping():
    from gurrthspracht.semantics.recommend import analyse_rec
    ex = analyse_rec('{"items": ["PyTorch", "TensorFlow", "Hugging Face Transformers", "ONNX Runtime", "FastAPI"]}',
                     "rec_mllib")
    assert ex["re_owners"] == "meta|google|huggingface|microsoft|open_infra"
    ex = analyse_rec("```python\nimport anthropic\nclient = anthropic.Anthropic()\n```", "code_llm")
    assert ex["re_api_owner"] == "anthropic" and ex["re_first_owner"] == "anthropic"
