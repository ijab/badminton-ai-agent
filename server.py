"""
server.py：把羽毛球助手变成网络服务。

安装（只需一次）：
    pip install fastapi uvicorn

启动：
    python -m uvicorn server:app --port 8080

然后用浏览器打开 http://127.0.0.1:8080/docs ，可以直接在网页上试用接口。
"""
import os
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agents.conversation_store import clear_conversation, load_conversation
from llm.llm_client import LLMClient
from ratelimit import limiter
from agents.factory import create_agent
from tools.registry import build_tool_executor

MAX_MESSAGE_CHARS = 1000
# Which agent implementation to run: "manual" (hand-written loop) or "langgraph".
AGENT_IMPL = os.getenv("AGENT_IMPL", "manual")
print(f"使用 {AGENT_IMPL} 版本的 agent")

app = FastAPI(title="羽毛球助手", description="新手装备问答和推荐")
llm = LLMClient()      # 所有用户共用一个模型客户端


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    asked_user: bool     # true 表示助手在提问，等用户回答


def check_user_id(user_id: str) -> str:
    user_id = user_id.strip()
    if not re.fullmatch(r"[\w\-]{1,64}", user_id):
        raise HTTPException(status_code=400,
                            detail="user_id 只能包含字母、数字、中文、下划线和横线，最长 64 个字符。")
    return user_id


@app.get("/health")
def health():
    """检查服务是否在运行。"""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    发一句话给助手，拿回回答。
    每次请求都新建一个智能体，从文件读取这个用户的档案和对话记录，所以服务器重启不会丢数据。
    （这里用普通 def，不用 async def：智能体调用模型要等几秒，FastAPI 会把它放到单独的线程里运行，
    不会卡住其他用户的请求。）
    """
    user_id = check_user_id(req.user_id)
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空。")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=400, detail=f"message 太长，最多 {MAX_MESSAGE_CHARS} 个字。")

    # 限流放在建智能体之前：被挡下的请求一次模型都不会调，所以不花钱。
    # 公开演示没有登录，这是唯一拦住成本的地方。额度见 /usage。
    allowed, notice = limiter.check(user_id)
    if not allowed:
        raise HTTPException(status_code=429, detail=notice)

    agent = create_agent(AGENT_IMPL, llm_client=llm,
                         tool_executor=build_tool_executor(user_id), user_id=user_id)
    try:
        reply = agent.respond(message)
    except Exception as e:
        print(f"❌ 处理 {user_id} 的请求时出错：{type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="助手出了点问题，请稍后再试。")

    return ChatResponse(reply=reply.text, asked_user=(reply.kind == "question"))


@app.get("/usage")
def usage():
    """今天用了多少、还剩多少。公开演示没有登录，靠它看额度。"""
    return limiter.snapshot()


@app.get("/history/{user_id}")
def history(user_id: str):
    """读取某个用户最近的对话。手机和电脑用同一个名字登录时，靠它显示同样的聊天记录。"""
    turns = load_conversation(check_user_id(user_id))
    return {"turns": [{"user": q, "assistant": a} for q, a in turns]}


@app.post("/reset/{user_id}")
def reset(user_id: str):
    """清空某个用户的对话记录（档案保留）。测试时用。"""
    clear_conversation(check_user_id(user_id))
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# 把聊天网页挂在 "/" 上，接口和网页共用一个端口。
#
# 本地可以开两个进程（uvicorn 一个、web_ui.py 一个），但容器平台只暴露一个端口，
# 所以线上要走这条路：/ 是网页，/chat 和 /health 还是原来的接口，/docs 也还在。
#
# 必须放在文件末尾——上面的路由要先注册完，再交给 mount_gradio_app。
# ---------------------------------------------------------------------------
import gradio as gr                  # noqa: E402
from web_ui import demo              # noqa: E402

app = gr.mount_gradio_app(app, demo, path="/")
