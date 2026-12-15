"""
tools/semantic_search.py: search the knowledge base by meaning.

How it works:
    1. An embedding model turns each knowledge section into a vector. Text with
       similar meaning gets similar vectors. This is done once, offline, and
       cached in knowledge/embeddings.json (built by embed_knowledge.py).
    2. At query time the question is embedded too, and compared against every
       section by cosine similarity (0-1; higher is closer).
    3. Return the 1-3 closest sections that also clear MIN_SIMILARITY.
    4. If nothing clears the threshold, fall back to keyword search. Semantic
       search is weak on very short queries such as a single product word.

The return format matches tools/search_knowledge.py, so the two are
interchangeable where agents/react_agent.py registers the tool.
"""
import hashlib
import json
import math
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools.search_knowledge import KNOWLEDGE_DIR, load_sections, search_knowledge

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL_ID", "gemini-embedding-001")
INDEX_FILE = os.path.join(KNOWLEDGE_DIR, "embeddings.json")

MAX_RESULTS = 3         # how many sections to return at most
MIN_SIMILARITY = 0.70   # below this, treat as "not found". Chosen with retrieval_eval.py --sweep
MAX_CHARS = 800         # truncate each section to this many characters
BATCH_SIZE = 20         # how many texts to send per embedding request

_client = None
_index = None


def get_client() -> OpenAI:
    """Same key and base URL as llm/llm_client.py (Gemini's OpenAI-compatible endpoint)."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))
    return _client


def normalize(vec: list) -> list:
    """Scale a vector to unit length, so a dot product is the cosine similarity."""
    length = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / length for x in vec]


def embed(texts: list) -> list:
    """Embed a list of texts, in batches so no single request gets too large."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        resp = get_client().embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(normalize(d.embedding) for d in resp.data)
    return vectors


def section_text(section: dict) -> str:
    """Text that gets embedded: title + body. The title carries most of the topic."""
    return f"{section['title']}\n{section['body']}"


def text_hash(text: str) -> str:
    """Content fingerprint. Changes when the knowledge base changes, which is how a
    stale embeddings.json is detected."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_index() -> list:
    """Load embeddings.json once. Warn if the knowledge base changed since it was built."""
    global _index
    if _index is None:
        if not os.path.exists(INDEX_FILE):
            raise FileNotFoundError("找不到 knowledge/embeddings.json，请先运行：python embed_knowledge.py")
        with open(INDEX_FILE, encoding="utf-8") as f:
            _index = json.load(f)["sections"]
        current = {text_hash(section_text(s)) for s in load_sections()}
        saved = {item["hash"] for item in _index}
        if current != saved:
            print("⚠️ 知识库改过了，embeddings.json 已过期。请重新运行：python embed_knowledge.py")
    return _index


def rank(query_vectors: list) -> list:
    """
    Score every knowledge section against each query vector, best first.
    Returns [[(similarity, section), ...], ...], aligned with query_vectors.
    """
    index = load_index()
    results = []
    for qv in query_vectors:
        scored = [(sum(a * b for a, b in zip(qv, item["vector"])), item) for item in index]
        scored.sort(key=lambda x: x[0], reverse=True)
        results.append(scored)
    return results


def not_found(query: str) -> str:
    return (f"知识库中没有找到和「{query}」相关的内容。"
            "请如实告诉用户你不确定，不要自己编造。")


def format_hits(query: str, scored: list, min_similarity: float = None) -> str:
    """
    Render ranked results as text for the model, in the same shape as keyword search.

    Hybrid retrieval: if no section clears the threshold, run keyword search instead.
    Semantic search handles long, colloquial questions; keyword search handles very
    short terms such as a product word or a spec code. They cover each other's gaps.
    """
    threshold = MIN_SIMILARITY if min_similarity is None else min_similarity
    hits = [(sc, s) for sc, s in scored[:MAX_RESULTS] if sc >= threshold]
    if not hits:
        keyword_result = search_knowledge(query)
        if "【" in keyword_result:          # keyword search found at least one section
            return keyword_result
        return not_found(query)
    # One threshold cannot separate every case: "can a broken racket be repaired
    # under warranty?" retrieves "when should you replace a shuttle?". So ask the
    # model to judge relevance itself and treat an off-topic hit as no hit.
    parts = ["以下是知识库里意思最接近的内容，不一定能回答这个问题。"
             "先判断它是否真的回答了用户的问题；如果不相关，就如实告诉用户你不确定，不要用它编答案。"]
    for sc, s in hits:
        body = s["body"]
        if len(body) > MAX_CHARS:
            body = body[:MAX_CHARS] + "…（内容较长，已截断）"
        parts.append(f"【{s['title']}】（来自 {s['file']}）\n{body}")
    return "\n\n".join(parts)


def semantic_search(query: str) -> str:
    """
    Search the badminton knowledge base by meaning. The user's own wording works
    as the query.

    If the embedding API fails (quota, network), fall back to keyword search so
    the tool stays usable instead of breaking.
    """
    query = query.strip()
    if not query:
        return "错误：查询内容不能为空。"
    try:
        scored = rank(embed([query]))[0]
    except FileNotFoundError:
        raise
    except Exception as e:
        print(f"⚠️ 语义搜索出错（{type(e).__name__}: {e}），改用关键词查找")
        return search_knowledge(query)
    return format_hits(query, scored)


if __name__ == "__main__":
    for q in ["我手比较小，拍柄握着太粗", "上下班路上能穿打球的鞋走路吗", "球鞋", "怎么提高反手"]:
        print(f">>> {q}")
        print("    " + semantic_search(q).splitlines()[0] + "\n")
