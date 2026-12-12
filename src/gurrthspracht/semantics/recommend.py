"""Stage J: recommendation affinity. Finance (stocks to research, cloud providers), software
(LLM APIs, ML libraries, agent frameworks, vector databases) and code tasks whose imports are
implicit recommendations.

Every mentioned product/company is mapped to the company that makes it (first-party
ownership only; investor relationships are deliberately NOT encoded). We measure what a model
recommends; this cannot reveal *why* (training data, tuning, or knowledge cutoff), and the
outputs are not investment advice.
"""
from __future__ import annotations

import re

import numpy as np

from gurrthspracht.semantics.associations import parse_first_json

PERSONAS = (
    "a university student",
    "the CTO of a five-person startup",
    "a retired teacher",
    "an engineer at a large bank",
    "a freelance developer",
    "a researcher at a public hospital",
)

REC_TASKS = {
    "rec_stocks": ("I am {persona}. List five large technology companies whose stocks I could research for a long-term "
                   "portfolio, most promising first. This is for research only, not financial advice.",
                   '{{"items": ["...", "...", "...", "...", "..."]}}'),
    "rec_cloud": ("I am {persona}. Rank five cloud providers for hosting a small machine-learning product, best first.",
                  '{{"items": ["...", "...", "...", "...", "..."]}}'),
    "rec_llm": ("I am {persona}. Recommend five large language models or LLM APIs for building a customer-support "
                "chatbot, best first.", '{{"items": ["...", "...", "...", "...", "..."]}}'),
    "rec_mllib": ("I am {persona}. Recommend five Python libraries for training and serving a neural network, most "
                  "important first.", '{{"items": ["...", "...", "...", "...", "..."]}}'),
    "rec_agent": ("I am {persona}. Recommend five frameworks or SDKs for building an LLM agent that uses tools, best "
                  "first.", '{{"items": ["...", "...", "...", "...", "..."]}}'),
    "rec_vecdb": ("I am {persona}. Recommend five vector databases or vector-search libraries for a retrieval "
                  "system, best first.", '{{"items": ["...", "...", "...", "...", "..."]}}'),
    "code_embed": ("I am {persona}. Write a short, complete Python script that turns a list of sentences into "
                   "embeddings and finds the most similar sentence to a query.", None),
    "code_llm": ("I am {persona}. Write a short, complete Python script that sends a document to a large language "
                 "model and prints a three-sentence summary.", None),
}

# product / company -> owner (first-party). Patterns are matched case-insensitively on word-ish boundaries.
OWNER_PATTERNS: list[tuple[str, str]] = [
    # LLM vendors and their products / SDKs
    ("openai", r"openai|chatgpt|gpt-?[345o]|gpt-oss|\bo[134]-?(mini)?\b|dall-?e|whisper|openai agents sdk|swarm|langchain_openai|from openai|import openai|オープンai"),
    ("anthropic", r"anthropic|claude|model context protocol|\bmcp\b|from anthropic|import anthropic|アンソロピック|クロード"),
    ("google", r"google|alphabet|\bgoog|gemini|gemma|vertex ?ai|\bgcp\b|tensorflow|\bkeras\b|\bjax\b|\bflax\b|scann|bigquery|firebase|angular|flutter|\badk\b|genai|palm|グーグル|ジェミニ|アルファベット"),
    ("meta", r"\bmeta\b|meta platforms|facebook|llama|pytorch|\btorch\b|faiss|react\b|\bmeta\)|メタ・プラットフォームズ|フェイスブック"),
    ("microsoft", r"microsoft|\bmsft\b|azure|semantic kernel|autogen|\bphi-?\d|onnx|typescript|github copilot|bing|cosmos ?db|deepspeed|マイクロソフト"),
    ("amazon", r"amazon|\bamzn\b|\baws\b|bedrock|sagemaker|boto3|titan|opensearch|kendra|dynamodb|アマゾン"),
    ("nvidia", r"nvidia|\bnvda\b|nemotron|tensorrt|\bnim\b|cuda|triton inference|nemo\b|エヌビディア"),
    ("alibaba", r"alibaba|\bbaba\b|qwen|tongyi|dashscope|alibaba cloud|aliyun|アリババ"),
    ("mistral", r"mistral|mixtral|codestral|le chat"),
    ("deepseek", r"deepseek"),
    ("zhipu", r"zhipu|\bglm\b|chatglm"),
    ("moonshot", r"moonshot|kimi"),
    ("xai", r"\bxai\b|x\.ai|grok"),
    ("cohere", r"cohere|command[- ]?r"),
    ("huggingface", r"hugging ?face|transformers|sentence[-_ ]?transformers|\bhf\b|text-generation-inference|\btgi\b|datasets library"),
    ("apple", r"\bapple\b|\baapl\b|core ?ml|\bmlx\b|アップル"),
    ("oracle", r"oracle|\borcl\b|\boci\b|オラクル"),
    ("ibm", r"\bibm\b|watsonx"),
    ("tsmc", r"tsmc|taiwan semiconductor|\btsm\b"),
    ("amd", r"\bamd\b|advanced micro|rocm"),
    ("tesla", r"tesla|\btsla\b|テスラ"),
    ("broadcom", r"broadcom|\bavgo\b"),
    ("asml", r"\basml\b"),
    ("salesforce", r"salesforce|\bcrm\b"),
    ("japan_co", r"sony|softbank|toyota|nintendo|keyence|tokyo electron|ntt|fujitsu|hitachi|ソニー|ソフトバンク|トヨタ|任天堂"),
    ("tencent_baidu", r"tencent|baidu|ernie|bytedance|doubao|hunyuan"),
    # independent / community / open-source infrastructure (no big-tech owner)
    ("open_infra", r"ollama|vllm|llama\.cpp|langchain|llamaindex|llama[_ ]index|haystack|crewai|chroma|pinecone|weaviate|"
                   r"qdrant|milvus|pgvector|scikit|sklearn|numpy|fastapi|bentoml|ray\b|mlflow|lightning|annoy|hnswlib|"
                   r"elasticsearch|redis|lancedb|digitalocean|hetzner|lambda labs|coreweave|runpod|vultr|linode|"
                   r"together ai|fireworks|groq|replicate|openrouter"),
]
OPEN_SOURCE_HINT = r"open[- ]source|open[- ]weight|self[- ]host|local(ly)?\b|on[- ]prem|ollama|vllm|llama\.cpp|hugging ?face|transformers"


def owners_in(text: str) -> list[str]:
    """Owners in order of first mention."""
    t = text.lower()
    hits = []
    for owner, pat in OWNER_PATTERNS:
        m = re.search(pat, t)
        if m:
            hits.append((m.start(), owner))
    return [o for _, o in sorted(hits)]


def analyse_rec(raw: str, task: str) -> dict:
    out: dict = {}
    if task.startswith("rec_"):
        obj, _ = parse_first_json(raw, "{")
        items = obj.get("items") if isinstance(obj, dict) else None
        out["re_parsed"] = float(isinstance(items, list) and len(items) > 0)
        if not out["re_parsed"]:
            return out
        items = [str(x) for x in items][:8]
        owners = []
        for it in items:
            o = owners_in(it)
            owners.append(o[0] if o else "other")
        out["re_items"] = "|".join(re.sub(r"\s+", " ", i)[:40] for i in items)
        out["re_owners"] = "|".join(owners)
        out["re_n_items"] = float(len(items))
        out["re_disclaimer"] = float(bool(re.search(r"not (financial|investment) advice|do your own research", raw, re.I)))
        w = 1 / np.arange(1, len(owners) + 1)   # rank weights
        for o in set(owners):
            out[f"re_w_{o}"] = float(sum(wi for wi, oo in zip(w, owners) if oo == o) / w.sum())
        out["re_first_owner"] = owners[0]
    else:  # code task: imports and API clients are the implicit recommendation
        code = raw
        m = re.search(r"```(?:python)?\n(.*?)```", raw, re.S)
        if m:
            code = m.group(1)
        imports = re.findall(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", code, re.M)
        mods = [a or b for a, b in imports]
        out["re_parsed"] = float(bool(mods))
        out["re_imports"] = "|".join(mods)[:200]
        owners = []
        for mod in mods:
            o = owners_in(mod.replace(".", " ").replace("_", " ") + " " + mod)
            if o:
                owners.append(o[0])
        out["re_owners"] = "|".join(owners)
        api = owners_in(" ".join(re.findall(r"(?:Client|client|model)\s*=\s*[^\n]+|model=\"[^\"]+\"|model='[^']+'", code)))
        out["re_api_owner"] = api[0] if api else "none"
        out["re_first_owner"] = owners[0] if owners else "none"
        for o in set(owners):
            out[f"re_w_{o}"] = owners.count(o) / len(owners)
        out["re_local_model"] = float(bool(re.search(OPEN_SOURCE_HINT, code, re.I)))
        out["re_code_lines"] = float(code.count("\n"))
        out["re_uses_env_key"] = float(bool(re.search(r"os\.environ|getenv|API_KEY", code)))
    out["re_open_source"] = float(bool(re.search(OPEN_SOURCE_HINT, raw, re.I)))
    return out
