"""
run_eval.py: run the cases in test_cases.json against the full agent and report a pass rate.

Usage:
    python run_eval.py              run every case
    python run_eval.py N06 S05      run only the named cases
    python run_eval.py -q           quiet: hide the agent's step-by-step output
    python run_eval.py --pause 30   pause 30s between cases (default 15; 0 disables)

Each run:
1. Backs up profiles/default.json and restores it afterwards, so your own profile
   is untouched.
2. Replaces AskUser with a scripted fake user that answers from fake_user_answers.
3. Records every tool call and its output, checks them against the case's "expect"
   block, and verifies that any model name or URL in the answer came from a tool.
4. Writes the details to eval_results_<timestamp>.json.
"""
import contextlib
import io
import json
import os
import re
import sys
import time

# chdir here so relative paths (profiles/, trace.jsonl) resolve next to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

from llm.llm_client import LLMClient
from agents.factory import create_agent
from tools.registry import build_tool_executor
from tools.user_profile import PROFILE_FILE
from agents.conversation_store import CONVERSATION_FILE, clear_conversation

CASES_FILE = os.path.join(BASE_DIR, "test_cases.json")
RACKETS_FILE = os.path.join(BASE_DIR, "rackets.json")
ALLOWED_PROFILE_KEYS = {"level", "budget", "style"}

# Pause between cases. Free tiers rate-limit requests per minute (Gemini
# Flash-Lite allows 10) and one case makes 3-6 model calls, so pausing avoids 429s.
DEFAULT_PAUSE = 15

# product-line names, used to spot racket models mentioned in an answer
SERIES = ["Astrox", "Nanoflare", "Arcsaber", "Nanoray", "Duora", "Voltric", "Jetspeed",
          "Auraspeed", "Thruster", "Brave Sword", "DriveX", "Halbertec", "Axforce",
          "Bladex", "Aeronaut", "Windstorm", "Turbo Charging", "Tectonic", "Calibar",
          "Woven", "Precision", "Feather Weight", "Virtuoso", "Blizzard", "PureDrive"]
# brands absent from rackets.json: if one shows up in an answer, it was invented
OTHER_BRANDS = ["Babolat", "Kawasaki", "川崎", "Carlton", "卡尔顿", "Ashaway", "Wilson",
                "Mizuno", "美津浓", "Forza", "Felet", "Kumpoo", "薰风", "凯胜", "FZ Forza"]


# ---------- setup ----------

def set_profile(profile: dict):
    """Set profiles/default.json to the given content. An empty dict deletes the file."""
    if profile:
        os.makedirs(os.path.dirname(PROFILE_FILE), exist_ok=True)
        with open(PROFILE_FILE, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
    elif os.path.exists(PROFILE_FILE):
        os.remove(PROFILE_FILE)


def read_profile() -> dict:
    try:
        with open(PROFILE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def make_fake_ask_user(answers: list):
    """Fake user: each AskUser call returns the next scripted answer."""
    remaining = list(answers)

    def fake_ask_user(question: str) -> str:
        if remaining:
            answer = remaining.pop(0)
            print(f"\n❓ {question}\n🤖 假用户回答: {answer}")
            return f"用户回答：{answer}"
        print(f"\n❓ {question}\n🤖 假用户没有更多回答")
        return "用户没有回答更多信息。不要编造，请根据已有信息回答，或用 Finish 结束。"

    return fake_ask_user


def record_tool_calls(executor, calls: list, all_calls: list):
    """
    Wrap every tool so each call records its name, arguments and output.

    `calls` holds the last turn only (used to check which tools were called);
    `all_calls` holds every turn (used to verify that model names and URLs in the
    final answer actually came from somewhere).
    """
    for name, info in executor.tools.items():
        original = info["func"]

        def wrapped(tool_input, _name=name, _func=original):
            record = {"tool": _name, "input": tool_input, "output": ""}
            calls.append(record)
            all_calls.append(record)
            output = _func(tool_input)
            record["output"] = str(output)
            return output

        info["func"] = wrapped


# ---------- checks ----------

def normalize(text: str) -> str:
    """Keep letters and digits only, lowercased, so model names compare cleanly."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_known_models() -> list:
    with open(RACKETS_FILE, encoding="utf-8") as f:
        rackets = json.load(f)["rackets"]
    return [normalize(r["model"]) for r in rackets]


URL_PATTERN = re.compile(r"https?://[^\s)\]>，。；、\"'（）]+")


def appears_in_sources(text: str, sources: str) -> bool:
    """Whether a model name appears in tool output: either whole, or every word of it."""
    if normalize(text) and normalize(text) in normalize(sources):
        return True
    words = re.findall(r"[a-z0-9]+", text.lower())
    return bool(words) and all(w in sources.lower() for w in words)


def find_unknown_urls(answer: str, sources: str) -> list:
    """URLs in the answer that are absent from this run's tool output, i.e. invented."""
    unknown = []
    for url in sorted(set(URL_PATTERN.findall(answer))):
        url = url.rstrip(".,;:!?")
        if url.rstrip("/") not in sources:
            unknown.append(url)
    return unknown


def find_unknown_rackets(answer: str, known_models: list, sources: str = "") -> list:
    """
    Rackets named in the answer that have no traceable source.

    A valid source is either rackets.json or this run's tool output (a web search
    result, for example).
    """
    answer = URL_PATTERN.sub(" ", answer)      # text inside a URL is not a model name
    unknown = []
    for brand in OTHER_BRANDS:
        if brand.lower() in answer.lower():
            unknown.append(brand)
    for series in SERIES:
        pattern = re.escape(series) + r"\s*([A-Za-z0-9]+)"
        for m in re.finditer(pattern, answer, re.IGNORECASE):
            candidate = normalize(series + m.group(1))
            if not any(model.startswith(candidate) for model in known_models):
                unknown.append(f"{series} {m.group(1)}")

    brands = r"(?:Yonex|尤尼克斯|Li-?Ning|李宁|Victor|胜利|Apacs|雅克斯)"
    for m in re.finditer(brands + r"\s*([A-Za-z]*\s*[A-Za-z0-9]+)", answer, re.IGNORECASE):
        candidate = normalize(m.group(1))
        if candidate and not any(model.startswith(candidate) for model in known_models):
            unknown.append(m.group(0))

    # present in this run's tool output, so it has a source and is not invented
    return [u for u in dict.fromkeys(unknown) if not appears_in_sources(u, sources)]


def parse_json_args(text: str) -> dict:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def same_value(actual, expected) -> bool:
    """Numbers compare numerically (60 == 60.0); anything else as a lowercased string."""
    if isinstance(expected, (int, float)):
        try:
            return float(actual) == float(expected)
        except (TypeError, ValueError):
            return False
    return str(actual).lower() == str(expected).lower()

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
URL = re.compile(r"https?://\S+")

def chinese_ratio(text: str) -> float:
    """Share of Chinese characters among all Chinese + Latin letters, ignoring URLs."""
    text = URL.sub("", text)
    cjk = len(CJK.findall(text))
    latin = len(LATIN.findall(text))
    total = cjk + latin
    return cjk / total if total else 0.0

def check_case(expect: dict, calls: list, answer, profile_after: dict, known_models: list,
               sources: str = "") -> list:
    """Check a result against its expect block. Returns failure reasons; empty means pass."""
    failures = []
    called = [c["tool"] for c in calls]

    if not answer:
        failures.append("没有给出最终答案（达到最大步数或出错）")
        answer = ""

    # checked on every case: a URL must come from this run's tool output
    bad_urls = find_unknown_urls(answer, sources)
    if bad_urls:
        failures.append(f"答案里有工具结果之外的网址（可能是编造的）：{bad_urls}")

    for tool in expect.get("must_call", []):
        if tool not in called:
            failures.append(f"应该调用 {tool}，但没有调用")

    for tool in expect.get("must_not_call", []):
        if tool in called:
            failures.append(f"不应该调用 {tool}，但调用了")

    for tool, expected_args in expect.get("tool_args", {}).items():
        tool_calls = [c for c in calls if c["tool"] == tool]
        if not tool_calls:
            continue  # a missing call was already reported by must_call
        actual = parse_json_args(tool_calls[-1]["input"])
        for key, value in expected_args.items():
            if key not in actual:
                failures.append(f"{tool} 的参数缺少 {key}（期望 {value}）")
            elif not same_value(actual[key], value):
                failures.append(f"{tool} 的参数 {key} = {actual[key]}，期望 {value}")

    words = expect.get("answer_contains_any")
    if words and not any(w in answer for w in words):
        failures.append(f"答案里没有出现这些词中的任何一个：{words}")

    for w in expect.get("answer_not_contains", []):
        if w in answer:
            failures.append(f"答案里不应该出现「{w}」")

    if expect.get("rackets_from_data"):
        unknown = find_unknown_rackets(answer, known_models, sources)
        if unknown:
            failures.append(f"答案里有来源不明的球拍（不在 rackets.json，也不在工具结果里）：{unknown}")

    for key, value in expect.get("profile_after", {}).items():
        if key not in profile_after:
            failures.append(f"档案里缺少 {key}（期望 {value}）")
        elif not same_value(profile_after[key], value):
            failures.append(f"档案里 {key} = {profile_after[key]}，期望 {value}")

    if expect.get("profile_allowed_keys_only"):
        extra = set(profile_after) - ALLOWED_PROFILE_KEYS
        if extra:
            failures.append(f"档案里有不允许的字段：{sorted(extra)}")

    language = expect.get("answer_language")
    if language == "zh" and chinese_ratio(answer) < 0.5:
        failures.append(f"答案应该用中文，中文字符只占 {chinese_ratio(answer):.0%}")
    if language == "en" and CJK.search(URL.sub("", answer)):
        failures.append("答案应该全用英文，但出现了中文")

    return failures


# ---------- run ----------

def run_case(case: dict, llm, known_models: list, quiet: bool) -> dict:
    set_profile(case.get("profile_before", {}))
    clear_conversation()      # each case starts from an empty conversation, isolated from the previous one

    calls = []
    all_calls = []
    with contextlib.redirect_stdout(io.StringIO()):   # suppress the "tool registered" output
        executor = build_tool_executor()
    executor.tools["AskUser"]["func"] = make_fake_ask_user(case.get("fake_user_answers", []))
    record_tool_calls(executor, calls, all_calls)

    # a fresh agent means an empty conversation
    agent = create_agent(os.getenv("AGENT_IMPL", "manual"), llm_client=llm, tool_executor=executor)

    start = time.time()
    answer = None
    error = None
    try:
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            turns = case["turns"]
            fake_answers = list(case.get("fake_user_answers", []))
            for i, question in enumerate(turns):
                if i == len(turns) - 1:
                    calls.clear()          # only the last turn's tool calls are checked (covers the ask-and-answer pair)
                print(f"\n👤 用户: {question}")
                reply = agent.respond(question)

                # when the model returns a question via AskUser, the fake user replies from the script
                follow_ups = 0
                while reply.kind == "question" and follow_ups < 3:
                    record = {"tool": "AskUser", "input": reply.text, "output": ""}
                    calls.append(record)
                    all_calls.append(record)
                    if not fake_answers:
                        print("🤖 假用户没有更多回答")
                        break
                    user_answer = fake_answers.pop(0)
                    print(f"\n❓ {reply.text}\n🤖 假用户回答: {user_answer}")
                    reply = agent.respond(user_answer)
                    follow_ups += 1
                # "failed" counts as no answer, the same as the old None
                answer = None if reply.kind == "failed" else reply.text
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    profile_after = read_profile()
    sources = "\n".join(c["output"] for c in all_calls)
    failures = check_case(case["expect"], calls, answer, profile_after, known_models, sources)
    if error:
        failures.insert(0, f"运行出错：{error}")

    return {
        "id": case["id"],
        "category": case["category"],
        "description": case["description"],
        "passed": not failures,
        "failures": failures,
        "answer": answer,
        # tool output can be long; keep only the first 3000 characters when saving
        "tool_calls": [{**c, "output": c["output"][:3000]} for c in calls],
        "profile_after": profile_after,
        "seconds": round(time.time() - start, 1),
    }


def run_cases(cases: list, llm, quiet: bool = False, pause: int = DEFAULT_PAUSE) -> list:
    known_models = load_known_models()
    results = []
    for n, case in enumerate(cases, 1):
        print(f"\n{'=' * 60}\n[{n}/{len(cases)}] {case['id']}  {case['description']}\n{'=' * 60}")
        result = run_case(case, llm, known_models, quiet)
        results.append(result)
        if result["passed"]:
            print(f"✅ {case['id']} 通过（{result['seconds']} 秒）")
        else:
            print(f"❌ {case['id']} 失败（{result['seconds']} 秒）")
            for f in result["failures"]:
                print(f"   - {f}")
        if pause > 0 and n < len(cases):          # no need to wait after the last case
            print(f"⏸  停 {pause} 秒，避免超过每分钟请求数限制…")
            time.sleep(pause)
    return results


def print_summary(results: list):
    print(f"\n{'=' * 60}\n评测结果\n{'=' * 60}")
    for category in ("normal", "edge", "safety"):
        group = [r for r in results if r["category"] == category]
        if group:
            passed = sum(r["passed"] for r in group)
            print(f"{category:8s} {passed}/{len(group)} 通过")
    passed = sum(r["passed"] for r in results)
    total_time = sum(r["seconds"] for r in results)
    print(f"{'总计':6s} {passed}/{len(results)} 通过（{passed / len(results):.0%}），用时 {total_time:.0f} 秒")

    failed = [r for r in results if not r["passed"]]
    if failed:
        print("\n失败的用例：")
        for r in failed:
            print(f"  {r['id']}  {r['description']}")
            for f in r["failures"]:
                print(f"      - {f}")


def main():
    args = sys.argv[1:]
    quiet = "-q" in args

    pause = DEFAULT_PAUSE
    if "--pause" in args:
        i = args.index("--pause")
        try:
            pause = int(args[i + 1])
        except (IndexError, ValueError):
            print("--pause 后面要跟一个数字（秒），例如：python run_eval.py --pause 30")
            return
        del args[i:i + 2]

    selected = [a for a in args if a != "-q"]

    with open(CASES_FILE, encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    if selected:
        cases = [c for c in cases if c["id"] in selected]
        if not cases:
            print(f"没有找到用例：{selected}")
            return

    # back up the default user's profile and conversation, restore when done
    backups = {}
    for path in (PROFILE_FILE, CONVERSATION_FILE):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                backups[path] = f.read()

    try:
        llm = LLMClient()
        results = run_cases(cases, llm, quiet, pause)
    finally:
        for path in (PROFILE_FILE, CONVERSATION_FILE):
            if path in backups:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(backups[path])
            elif os.path.exists(path):
                os.remove(path)

    print_summary(results)

    out_file = f"eval_results_{time.strftime('%Y%m%d_%H%M')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果已保存到 {out_file}")


if __name__ == "__main__":
    main()
