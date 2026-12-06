"""
对话记录：每个用户一个文件，保存在 conversations 文件夹里，程序重启也不会丢。

    conversations/default.json
    conversations/<用户ID>.json

文件内容是一个列表，每一项是一轮对话：{"user": 用户的话, "assistant": 助手的回答}
"""
import json
import os

from save_user_profile import BASE_DIR, DEFAULT_USER, profile_path

CONVERSATIONS_DIR = os.path.join(BASE_DIR, "conversations")
MAX_TURNS = 10          # 文件里最多保留几轮。放进提示词的轮数由 ReAct.py 决定


def conversation_path(user_id: str = DEFAULT_USER) -> str:
    """和档案用同样的文件名规则，用户 ID 不安全的字符会被替换掉。"""
    filename = os.path.basename(profile_path(user_id))
    return os.path.join(CONVERSATIONS_DIR, filename)


# 默认用户的对话文件。run_eval.py 用它来清空和恢复
CONVERSATION_FILE = conversation_path(DEFAULT_USER)


def load_conversation(user_id: str = DEFAULT_USER) -> list:
    """读取对话记录，返回 [(用户的话, 助手的回答), ...]。"""
    try:
        with open(conversation_path(user_id), encoding="utf-8") as f:
            turns = json.load(f)
        return [(t["user"], t["assistant"]) for t in turns]
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
        return []


def save_conversation(user_id: str, conversation: list):
    """保存最近 MAX_TURNS 轮对话。"""
    os.makedirs(CONVERSATIONS_DIR, exist_ok=True)
    turns = [{"user": q, "assistant": a} for q, a in conversation[-MAX_TURNS:]]
    with open(conversation_path(user_id), "w", encoding="utf-8") as f:
        json.dump(turns, f, ensure_ascii=False, indent=2)


def clear_conversation(user_id: str = DEFAULT_USER):
    """删除某个用户的对话记录。"""
    path = conversation_path(user_id)
    if os.path.exists(path):
        os.remove(path)
