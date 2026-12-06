"""
check_llm.py：检查大模型连接是否正常。运行：python check_llm.py
依次检查：.env 配置 → 模型列表 → 普通调用 → 流式调用
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

base_url = os.getenv("LLM_BASE_URL")
model = os.getenv("LLM_MODEL_ID")
key = os.getenv("LLM_API_KEY") or ""

print("=== 1. .env 配置 ===")
print(f"LLM_BASE_URL = {base_url}")
print(f"LLM_MODEL_ID = {model}")
print(f"LLM_API_KEY  = {key[:6]}…（共 {len(key)} 个字符）" if key else "LLM_API_KEY  = （空）")
print(f"LLM_TIMEOUT  = {os.getenv('LLM_TIMEOUT')}")

client = OpenAI(base_url=base_url, api_key=key, timeout=30)


def run(title, func):
    print(f"\n=== {title} ===")
    start = time.time()
    try:
        func()
        print(f"✅ 成功，用时 {time.time() - start:.1f} 秒")
        return True
    except Exception as e:
        print(f"❌ 失败，用时 {time.time() - start:.1f} 秒")
        print(f"   错误类型：{type(e).__name__}")
        print(f"   错误信息：{str(e)[:500]}")
        return False


def list_models():
    names = [m.id for m in client.models.list()]
    print(f"共 {len(names)} 个模型。名字里带 flash 的：")
    for n in names:
        if "flash" in n.lower():
            print(f"   {n}")
    print(f"你设置的模型 {model} {'在列表里 ✅' if model in names or f'models/{model}' in names else '不在列表里 ⚠️'}")


def plain_call():
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "用一句话介绍羽毛球。"}],
        max_tokens=100,
    )
    print(f"回答：{resp.choices[0].message.content}")


def stream_call():
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "用一句话介绍羽毛球。"}],
        max_tokens=100,
        stream=True,
        stop=["Observation:"],
    )
    print("回答：", end="")
    for chunk in resp:
        if chunk.choices:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
    print()


run("2. 模型列表", list_models)
if run("3. 普通调用", plain_call):
    run("4. 流式调用（和 ReAct 一样的方式）", stream_call)
