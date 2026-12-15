"""
embed_knowledge.py：把知识库的每一段变成向量，保存到 knowledge/embeddings.json。

什么时候运行：
    - 第一次使用语义搜索前
    - 每次修改 knowledge 文件夹里的 md 文件之后

用法：
    python embed_knowledge.py
"""
import json
import time

from tools.search_knowledge import load_sections
from tools.semantic_search import EMBED_MODEL, INDEX_FILE, embed, section_text, text_hash


def main():
    sections = load_sections()
    texts = [section_text(s) for s in sections]
    print(f"共 {len(sections)} 段知识，用 {EMBED_MODEL} 生成向量…")

    start = time.time()
    try:
        vectors = embed(texts)
    except Exception as e:
        print(f"❌ 出错了：{type(e).__name__}: {e}")
        print("可以检查：.env 里的 LLM_API_KEY 和 LLM_BASE_URL 是否是 Gemini 的；"
              "如果提示模型不存在，在 .env 里加一行 EMBED_MODEL_ID=<正确的模型名>")
        return

    index = [{"file": s["file"], "title": s["title"], "body": s["body"],
              "hash": text_hash(t), "vector": v}
             for s, t, v in zip(sections, texts, vectors)]
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump({"model": EMBED_MODEL, "sections": index}, f, ensure_ascii=False)

    print(f"✅ 完成，用时 {time.time() - start:.1f} 秒。每个向量有 {len(vectors[0])} 个数字。")
    print(f"已保存到 {INDEX_FILE}")


if __name__ == "__main__":
    main()
