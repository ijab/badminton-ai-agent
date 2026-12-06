import os
import re

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")

# 问句里常见、但对找内容没有帮助的词
STOP_WORDS = {"什么", "是什", "么意", "意思", "怎么", "么选", "有什", "么区", "区别",
              "如何", "应该", "可以", "我想", "一个", "请问", "一下", "多少", "哪个",
              "还是", "的区", "么是", "是不", "不是", "需要", "为什", "么要"}

MAX_RESULTS = 2         # 最多返回几段
MIN_SCORE = 3           # 低于这个分数，就当作没找到
MIN_COVERAGE = 0.35     # 命中率：问题里的词至少要匹配上 35% 的分数
MAX_CHARS = 800         # 每段最多返回多少字，控制上下文长度


def load_sections():
    """把 knowledge 文件夹里的每个 md 文件按 ## 切成小段。"""
    sections = []
    for name in sorted(os.listdir(KNOWLEDGE_DIR)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(KNOWLEDGE_DIR, name), encoding="utf-8") as f:
            text = f.read()
        for part in re.split(r"\n(?=## )", text):
            if not part.startswith("## "):
                continue  # 跳过文件开头的一级标题
            title, _, body = part.partition("\n")
            sections.append({"file": name,
                             "title": title[3:].strip(),
                             "body": body.strip()})
    return sections


def tokenize(text: str) -> set:
    """
    把文字拆成可以比较的小片段：
    - 中文：每两个相邻的字一组（"进攻拍" → "进攻"、"攻拍"）
    - 英文和数字：整个词（"4U"、"G5"、"77"）
    """
    text = text.lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))
    for chunk in re.findall(r"[一-鿿]+", text):
        tokens.update(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return tokens - STOP_WORDS


def score(query_tokens: set, section: dict) -> int:
    """标题里命中的词算 3 分，正文里命中的算 1 分。"""
    title_tokens = tokenize(section["title"])
    body_tokens = tokenize(section["body"])
    return sum(3 if t in title_tokens else 1 if t in body_tokens else 0
               for t in query_tokens)


AMBIGUOUS_HINT = ("「羽毛球」这个词太宽泛：它既指这项运动，也指球本身。请换成具体的词再查一次："
                  "球本身用 球速、毛片球、尼龙球、鹅毛；球鞋用 球鞋；球拍用 进攻拍、拉线磅数、4U。")


def search_knowledge(query: str) -> str:
    """
    在羽毛球知识库里查找和问题相关的内容。
    query 是用户的问题或关键词，例如：进攻拍是什么意思
    """
    query = query.strip()
    if not query:
        return "错误：查询内容不能为空。"

    query_tokens = tokenize(query)

    # 「羽毛球」既指这项运动，也指球本身，知识库里到处都有，单独用区分不出任何东西。
    # 除非问的是球鞋，否则去掉它，只用其他词来查。
    ambiguous = "羽毛球" in query and "鞋" not in query
    if ambiguous:
        query_tokens -= {"羽毛", "毛球"}

    if not query_tokens:
        if ambiguous:
            return AMBIGUOUS_HINT
        return "错误：查询太短，请用关键词查询，例如：进攻拍、拉线磅数、球速。"

    ranked = sorted(((score(query_tokens, s), s) for s in load_sections()),
                    key=lambda x: x[0], reverse=True)

    # 满分 = 每个词都在标题里命中（每个 3 分）
    full_score = 3 * len(query_tokens)
    hits = [(sc, s) for sc, s in ranked[:MAX_RESULTS]
            if sc >= MIN_SCORE and sc / full_score >= MIN_COVERAGE]

    if not hits:
        if ambiguous:
            return AMBIGUOUS_HINT
        return (f"知识库中没有找到和「{query}」相关的内容。"
                "请如实告诉用户你不确定，不要自己编造。")

    parts = []
    for sc, s in hits:
        body = s["body"]
        if len(body) > MAX_CHARS:
            body = body[:MAX_CHARS] + "…（内容较长，已截断）"
        parts.append(f"【{s['title']}】（来自 {s['file']}）\n{body}")
    return "\n\n".join(parts)


if __name__ == "__main__":
    tests = [
        "进攻拍是什么意思",
        "4U和5U有什么区别",
        "鹅毛球还是鸭毛球",
        "为什么要买羽毛球鞋，跑鞋可以吗",
        "球速77适合什么温度",
        "新手拉多少磅",
        "拉线磅数",
        "G5是什么",
        "在哪里买球拍最便宜",
        "怎么提高反手",
    ]
    for t in tests:
        result = search_knowledge(t)
        first_line = result.splitlines()[0]
        print(f">>> {t}\n    {first_line}\n")
