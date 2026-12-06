"""
用户档案：每个用户一个文件，保存在 profiles 文件夹里。

    profiles/default.json   ← 没有指定用户时用这个（自己测试、跑评测）
    profiles/<用户ID>.json
"""
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILES_DIR = os.path.join(BASE_DIR, "profiles")
DEFAULT_USER = "default"

# 允许用户或模型用中文或英文
LEVEL_MAP = {"新手": "beginner", "入门": "beginner", "进阶": "intermediate",
             "中级": "intermediate", "高水平": "advanced", "高级": "advanced"}
STYLE_MAP = {"进攻": "attack", "防守": "defense", "速度": "defense",
             "均衡": "balanced", "平衡": "balanced"}


def profile_path(user_id: str = DEFAULT_USER) -> str:
    """
    用户 ID 会变成文件名，所以只保留字母、数字、中文、下划线和横线。
    这样别人就不能用 "../" 之类的 ID 去读写其他文件。
    """
    safe_id = re.sub(r"[^\w\-]", "_", str(user_id)).strip("._") or DEFAULT_USER
    return os.path.join(PROFILES_DIR, f"{safe_id[:64]}.json")


# 默认用户的档案路径。run_eval.py 用它来设置和恢复档案
PROFILE_FILE = profile_path(DEFAULT_USER)


def load_user_profile(user_id: str = DEFAULT_USER) -> dict:
    try:
        with open(profile_path(user_id), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}       # 新用户，还没有档案
    except json.JSONDecodeError:
        return {}       # 文件损坏，从头开始


def _save(user_id: str, tool_input: str) -> str:
    try:
        args = json.loads(tool_input)
    except json.JSONDecodeError:
        return ('错误：参数必须是 JSON，例如 '
                '{"level": "beginner", "budget": 60, "style": "attack"}')
    if not isinstance(args, dict):
        return '错误：参数必须是 JSON 对象，例如 {"budget": 80}'

    unknown = set(args) - {"level", "budget", "style"}
    if unknown:
        return (f"保存失败：档案不能保存 {sorted(unknown)}。"
                "档案只能保存 level、budget、style。请如实告诉用户无法记录这些信息。")

    level = LEVEL_MAP.get(args.get("level"), args.get("level"))
    style = STYLE_MAP.get(args.get("style"), args.get("style"))
    budget = args.get("budget")

    profile = load_user_profile(user_id)
    changed = False
    if level in ("beginner", "intermediate", "advanced"):
        profile["level"] = level
        changed = True
    if isinstance(budget, (int, float)) and budget > 0:
        profile["budget"] = budget
        changed = True
    if style in ("attack", "defense", "balanced"):
        profile["style"] = style
        changed = True

    if not changed:
        return ("保存失败：没有可以保存的有效信息。level 只能是 beginner/intermediate/advanced，"
                "budget 是美元数字，style 只能是 attack/defense/balanced。")

    os.makedirs(PROFILES_DIR, exist_ok=True)
    with open(profile_path(user_id), "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    return f"已保存。当前用户档案：{json.dumps(profile, ensure_ascii=False)}"


def make_save_user_profile(user_id: str = DEFAULT_USER):
    """
    给某个用户生成一个专属的"保存档案"工具。
    工具只接收模型传来的一个参数，但它记得自己属于哪个用户（这叫闭包）。
    """
    def save_user_profile(tool_input: str) -> str:
        return _save(user_id, tool_input)
    return save_user_profile


# 兼容旧代码：不指定用户时，保存到默认用户
save_user_profile = make_save_user_profile(DEFAULT_USER)


if __name__ == "__main__":
    a = make_save_user_profile("xiaowang")
    b = make_save_user_profile("laozhang")
    print(a('{"level": "beginner", "budget": 60}'))
    print(b('{"level": "advanced", "budget": 250, "style": "attack"}'))
    print(a('{"budget": 80}'))
    print("xiaowang:", load_user_profile("xiaowang"))
    print("laozhang:", load_user_profile("laozhang"))
