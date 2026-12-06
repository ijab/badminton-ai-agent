import json
import os

RACKETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rackets.json")
 
# 允许用户或模型用中文或英文
LEVEL_MAP = {"新手": "beginner", "入门": "beginner", "进阶": "intermediate",
             "中级": "intermediate", "高水平": "advanced", "高级": "advanced"}
STYLE_MAP = {"进攻": "attack", "防守": "defense", "速度": "defense",
             "均衡": "balanced", "平衡": "balanced"}
 
 
def load_rackets():
    with open(RACKETS_FILE, encoding="utf-8") as f:
        return json.load(f)["rackets"]

def recommend_racket(tool_input: str) -> str:
    """
    Based on player's level, budget, style find recommended rackets
    tool_input: json string, for instance:
    {"level": "beginner", "budget": 60, "style": "attack"}
    level and budget are required; style is optional
    """

    try:
        args = json.loads(tool_input)
    except json.JSONDecodeError:
        return ('Error:input arguments must be a json string, like ' 
                '{"level": "beginner", "budget": 60, "style": "attack"}')

    level = LEVEL_MAP.get(args.get("level"), args.get("level"))
    style = STYLE_MAP.get(args.get("style"), args.get("style"))
    budget = args.get("budget")

    missing = []
    if level not in ("beginner", "intermediate", "advanced"):
        missing.append("水平（新手/进阶/高级）")
    if not isinstance(budget, (int, float)):
        missing.append("预算（美元）")
    if missing:
        return f"Missing information:{','.join(missing)}.Please ask users, then call this tool."

    if style and style not in ("attack", "defense", "balanced"):
        return "Error: style must be attack, defense or balanced"

    results = [
        r for r in load_rackets()
        if level in r["level"]
        and r["price_usd_min"] <= budget
        and (not style or r["style"] == style)
    ]

    if not results:
        return (f"Cannot find matched rackets(level={level},budget=${budget},style={style or 'any'}.)"
                "May suggest users to increase budget or do not limit style.")

    results.sort(key=lambda r: budget - r["price_usd_min"])
    lines = []
    for r in results[:3]:
        price = f"${r['price_usd_min']}-{r['price_usd_max']}"

        if not r["price_verified"]:
            price += "(Estimated)"

        lines.append(f"- {r['brand']} {r['model']} | {r['style']} | {r['flex']} | "
                    f"{r['weight']} | {price} | {r['notes_cn']}")

    return f"找到{len(results)}支，推荐以下{len(lines)}支：\n" + "\n".join(lines)

if __name__ == "__main__":
    tests = [
        '{"level": "beginner", "budget": 60, "style": "attack"}',
        '{"level": "新手", "budget": 50}',
        '{"level": "intermediate", "budget": 150, "style": "均衡"}',
        '{"budget": 100}',
        '{"level": "beginner", "budget": 20}',
        'beginner, 60',
    ]
    for t in tests:
        print(f">>> {t}\n{recommend_racket(t)}\n")