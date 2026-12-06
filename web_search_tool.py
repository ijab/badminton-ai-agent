"""
web_search：用 Tavily 上网搜索羽毛球装备的型号、价格和购买链接。

准备：在 .env 里加一行
    TAVILY_API_KEY=tvly-你的key
免费额度每月 1000，用 basic 模式最省。
"""
import os
import re
from urllib.parse import urljoin

import httpx                    # 安装 openai 时已经一起装好了
from dotenv import load_dotenv

load_dotenv()

TAVILY_URL = "https://api.tavily.com/search"
MAX_RESULTS = 5          # 每次最多返回几条结果
MAX_CONTENT = 500        # 每条结果最多保留多少字，控制上下文长度（补全后的网址比较长）
TIMEOUT = 20             # 秒


def web_search(query: str) -> str:
    """
    上网搜索。query 是一句搜索词，建议用英文，例如：
    beginner badminton shoes wide feet under $80
    """
    query = query.strip()
    if not query:
        return "错误：搜索词不能为空。"

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "错误：.env 里没有设置 TAVILY_API_KEY，暂时无法上网搜索。请如实告诉用户。"

    try:
        resp = httpx.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "search_depth": "basic", "max_results": MAX_RESULTS},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except httpx.TimeoutException:
        return "错误：搜索超时。请告诉用户稍后再试，不要自己编造结果。"
    except httpx.HTTPStatusError as e:
        return (f"错误：搜索失败（HTTP {e.response.status_code}）。"
                "请告诉用户稍后再试，不要自己编造结果。")
    except Exception as e:
        return f"错误：搜索失败（{type(e).__name__}）。请告诉用户稍后再试，不要自己编造结果。"

    if not results:
        return f"没有搜到和「{query}」相关的结果。可以换一个搜索词，或如实告诉用户。"

    lines = [f"搜索「{query}」的结果："]
    for i, r in enumerate(results, 1):
        content = " ".join((r.get("content") or "").split())   # 去掉多余的换行和空格
        # 摘要里的链接常常只有路径，例如 (/products/xxx)。补成完整网址，模型就不用自己拼了
        page_url = r.get("url", "")
        content = re.sub(r"\]\((/[^)\s]*)\)",
                         lambda m: "](" + urljoin(page_url, m.group(1)) + ")", content)
        if len(content) > MAX_CONTENT:
            content = content[:MAX_CONTENT] + "…"
        lines.append(f"[{i}] {r.get('title', '')}\n网址：{r.get('url', '')}\n摘要：{content}")
    lines.append("注意：推荐时只能使用以上结果里出现的型号、价格和网址，不要自己编写。"
                 "选购标准以知识库为准。")
    return "\n\n".join(lines)


if __name__ == "__main__":
    print(web_search("best badminton shoes for beginners wide feet under $80"))
