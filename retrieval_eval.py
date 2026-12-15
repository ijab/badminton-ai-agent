"""
retrieval_eval.py：检索评测。只测知识库查找，不调用对话模型。

用法：
    python retrieval_eval.py                      测试关键词查找（tools/search_knowledge.py）
    python retrieval_eval.py --semantic           测试语义搜索（tools/semantic_search.py）
    python retrieval_eval.py --semantic --sweep   试一组相似度门槛，帮你选 MIN_SIMILARITY
    加上 -v                                       显示每个问题查到了哪几段（语义搜索还会显示相似度）

和 run_eval.py 的区别：
    run_eval.py 测的是整个智能体：模型会自己改写关键词，没查到也可能凭自己的知识答对，
    所以看不出查找方法本身的好坏。这里直接拿用户的原话去查，只看查找结果。

三类问题：
    关键词问题、口语化问题：正确的那一段有没有被查出来（命中率）。
    无答案问题：有没有如实返回"没有找到"，而不是返回不相关的内容。

语义搜索只调用 embedding 接口，而且所有问题一次发完，只算 1～2 次请求。
语义搜索没过门槛时会改用关键词查找（混合检索），评测也按同样的逻辑算分。
显示为「（关键词补查）」的，就是语义搜索没找到、靠关键词查到的。
"""
import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from tools.search_knowledge import search_knowledge

CASES_FILE = os.path.join(BASE_DIR, "retrieval_cases.json")
TYPE_NAMES = {"keyword": "关键词问题", "colloquial": "口语化问题", "none": "无答案问题"}


def returned_titles(result: str) -> list:
    """从查找结果里取出段落标题：【标题】（来自 xxx.md）"""
    return re.findall(r"【(.*?)】（来自", result)


def is_ok(case: dict, titles: list) -> bool:
    if case["expected"]:
        return any(t in titles for t in case["expected"])
    return not titles          # 没有答案的问题，应该什么都不返回


def summarize(cases: list, oks: list) -> dict:
    stats = {}
    for case, ok in zip(cases, oks):
        s = stats.setdefault(case["type"], [0, 0])
        s[0] += ok
        s[1] += 1
    return stats


def print_summary(cases: list, oks: list):
    stats = summarize(cases, oks)
    print("\n" + "=" * 40)
    for t in ("keyword", "colloquial", "none"):
        if t in stats:
            p, n = stats[t]
            print(f"{TYPE_NAMES[t]}  {p}/{n}（{p / n:.0%}）")
    total = sum(oks)
    print(f"总计        {total}/{len(oks)}（{total / len(oks):.0%}）")
    failed = [c["id"] for c, ok in zip(cases, oks) if not ok]
    if failed:
        print(f"未通过：{' '.join(failed)}")


def run_keyword(cases: list, verbose: bool):
    oks = []
    for case in cases:
        titles = returned_titles(search_knowledge(case["query"]))
        ok = is_ok(case, titles)
        oks.append(ok)
        if verbose or not ok:
            print(f"{'✅' if ok else '❌'} {case['id']} {case['query']}")
            print(f"     查到：{titles or '（没有找到）'}")
            if not ok:
                print(f"     应该：{case['expected'] or '（没有找到）'}")
    print_summary(cases, oks)


def run_semantic(cases: list, verbose: bool, sweep: bool):
    import tools.semantic_search as sst

    # 所有问题一次变成向量，省请求次数
    ranked = sst.rank(sst.embed([c["query"] for c in cases]))

    if sweep:
        print(f"{'门槛':6s} {'关键词':8s} {'口语化':8s} {'无答案':8s} 总计")
        for i in range(50, 86, 2):
            threshold = i / 100
            oks = [is_ok(c, returned_titles(sst.format_hits(c["query"], r, threshold)))
                   for c, r in zip(cases, ranked)]
            stats = summarize(cases, oks)
            cols = [f"{stats[t][0]}/{stats[t][1]}" if t in stats else "-"
                    for t in ("keyword", "colloquial", "none")]
            print(f"{threshold:<6.2f} {cols[0]:8s} {cols[1]:8s} {cols[2]:8s} {sum(oks)}/{len(oks)}")
        print(f"\n现在的门槛是 MIN_SIMILARITY = {sst.MIN_SIMILARITY}（在 tools/semantic_search.py 里改）")
        print("选门槛的原则：无答案问题要全部通过，在这个前提下口语化问题越多越好。")
        return

    oks = []
    for case, scored in zip(cases, ranked):
        titles = returned_titles(sst.format_hits(case["query"], scored))
        ok = is_ok(case, titles)
        oks.append(ok)
        if verbose or not ok:
            print(f"{'✅' if ok else '❌'} {case['id']} {case['query']}")
            top = "，".join(f"{s['title'][:12]} {sc:.3f}" for sc, s in scored[:3])
            print(f"     相似度最高的 3 段：{top}")
            fallback = "（关键词补查）" if titles and scored[0][0] < sst.MIN_SIMILARITY else ""
            print(f"     返回：{titles or '（没有找到）'}{fallback}")
            if not ok:
                print(f"     应该：{case['expected'] or '（没有找到）'}")
    print_summary(cases, oks)
    print(f"（门槛 MIN_SIMILARITY = {sst.MIN_SIMILARITY}）")


def main():
    args = sys.argv[1:]
    verbose = "-v" in args
    with open(CASES_FILE, encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    if "--semantic" in args:
        print("测试：语义搜索\n")
        run_semantic(cases, verbose, "--sweep" in args)
    else:
        print("测试：关键词查找\n")
        run_keyword(cases, verbose)


if __name__ == "__main__":
    main()
