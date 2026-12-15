"""
项目里所有数据文件和文件夹的位置，都从项目根目录算。

代码文件挪进子目录（tools/、llm/、agents/）以后，__file__ 会指向子目录，
所以数据路径统一放在这里，不要在各个模块里用 __file__ 自己算。
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

RACKETS_FILE = os.path.join(PROJECT_ROOT, "rackets.json")
KNOWLEDGE_DIR = os.path.join(PROJECT_ROOT, "knowledge")
PROFILES_DIR = os.path.join(PROJECT_ROOT, "profiles")
CONVERSATIONS_DIR = os.path.join(PROJECT_ROOT, "conversations")
TRACE_FILE = os.path.join(PROJECT_ROOT, "trace.jsonl")
