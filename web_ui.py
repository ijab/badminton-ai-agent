"""
web_ui.py：羽毛球助手的聊天网页。

安装（只需一次）：
    pip install gradio

两种跑法：

1. 本地开发 —— 两个进程，用名字区分用户
       窗口 1：python -m uvicorn server:app --port 8080      ← 先启动接口
       窗口 2：python web_ui.py                               ← 再启动网页
   然后用浏览器打开 http://127.0.0.1:7860
   同一个 Wi-Fi 下的手机，打开 http://<这台电脑的IP>:7860 也能用。

2. 部署 —— 一个进程，接口和网页共用一个端口
   server.py 末尾用 mount_gradio_app 把这个页面挂在 "/" 上。
   容器平台（App Runner、ECS 等）只暴露一个端口，所以线上必须走这种方式。

环境变量：
    PORT           接口监听的端口。挂载模式下网页要调自己，靠它拼出地址。
    API_BASE_URL   直接指定接口地址，优先于 PORT。一般不用设。
    PUBLIC_DEMO    设成 1 进入公开演示模式，见下面 PUBLIC_DEMO 的注释。
"""
import json
import os
import re
import uuid

import gradio as gr
import httpx

# 挂在 server.py 里时，接口就是本进程自己，端口由 PORT 决定（容器里是 8080）。
# 单独跑 web_ui.py 时，接口在另一个进程的 8080 端口。
SERVER_URL = os.getenv("API_BASE_URL") or f"http://127.0.0.1:{os.getenv('PORT', '8080')}"

# 公开演示模式。
# 名字是唯一的身份，谁填 ijab 就能读到 ijab 的全部聊天记录——本地自己用没问题，
# 挂到公网上就是漏洞。所以演示模式里不让访客填名字：每打开一次页面自动分配一个
# 随机 id，访客之间互相看不到对话。代价是刷新页面等于重新开始，多设备同步用不了，
# 这两个功能在演示场景下也没有意义。
PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "").strip().lower() in ("1", "true", "yes")

TIMEOUT = 120          # 智能体可能要查好几次资料，多等一会儿
CHECK_EVERY = 10       # 每隔几秒检查一次另一台设备有没有新对话
BUSY = "__busy__"      # 自己正在等回答时，暂停检查，免得把自己的新对话当成别人的

# Interface language. The knowledge base is in Chinese, but the model answers
# in whatever language the visitor writes in (rule 19 in agents/react_agent.py), so the page
# only needs its own wording translated. Default zh for local use; the
# Dockerfile sets UI_LANG=en so the public demo greets English speakers.
UI_LANG = "en" if os.getenv("UI_LANG", "zh").strip().lower().startswith("en") else "zh"

STRINGS = {
    "zh": {
        "title": "羽毛球装备小助手",
        "header": "# 🏸 羽毛球装备小助手\n新手和初中级球友的装备问答和推荐",
        "welcome": """你好，{name}！我是羽毛球装备小助手 🏸

我可以帮你：
- **解答装备问题**：进攻拍和防守拍有什么区别？4U 和 5U 怎么选？
- **推荐球拍、球鞋、球**：告诉我你的水平和预算，我帮你挑，并给出购买链接

下面有几个示例问题，点一下就能问，也可以直接打字。
手机和电脑用同一个名字，就能看到同样的聊天记录。另一台设备上有新对话时，这里会提醒你。""",
        "welcome_demo": """你好！我是羽毛球装备小助手 🏸

我可以帮你：
- **解答装备问题**：进攻拍和防守拍有什么区别？4U 和 5U 怎么选？
- **推荐球拍、球鞋、球**：告诉我你的水平和预算，我帮你挑，并给出购买链接

下面有几个示例问题，点一下就能问，也可以直接打字。
这是公开演示，每次打开页面都是一段新的对话，刷新后不保留。""",
        "examples": [
            "我是新手，预算60美元，推荐一支拍子",
            "进攻拍和防守拍有什么区别？",
            "新手球拍拉多少磅？",
            "跑鞋能打羽毛球吗？",
            "冬天室内比较冷，应该用什么球速的球？",
        ],
        "name_label": "你的名字",
        "name_placeholder": "例如：xiaowang 或 小王",
        "name_info": "用来记住你的水平、预算和之前聊过的内容",
        "name_bad": "名字只能用中文、字母、数字、下划线和横线，不能有空格。",
        "start_btn": "开始聊天",
        "chat_label": "对话",
        "msg_placeholder": "输入你的问题，按回车发送",
        "send_btn": "发送",
        "refresh_btn": "刷新",
        "reset_btn": "清空对话",
        "examples_label": "**示例问题**（点一下直接提问）",
        "new_notice": "📩 你在另一台设备上有新的对话，点这里查看",
        "thinking": "⏳ 正在查资料，请稍等…",
        "no_connect": "⚠️ 连不上助手服务。请先运行：python -m uvicorn server:app --port 8080",
        "too_slow": "⚠️ 助手想得太久了，请再试一次。",
        "generic_error": "助手出了点问题，请稍后再试。",
        "history_failed": "没能读取之前的对话。",
        "reset_failed": "连不上助手服务，没能清空。",
    },
    "en": {
        "title": "Badminton Gear Assistant",
        "header": "# 🏸 Badminton Gear Assistant\nGear questions and recommendations for beginners and improvers",
        "welcome": """Hi {name}! I'm your badminton gear assistant 🏸

I can help you:
- **Answer gear questions**: What is the difference between an attacking and a defensive racket? 4U or 5U?
- **Recommend rackets, shoes and shuttles**: tell me your level and budget and I'll pick some, with links

There are a few example questions below. Click one, or just type.
Use the same name on your phone and your computer to see the same conversation. You'll be told here when there is a new one on your other device.""",
        "welcome_demo": """Hi! I'm your badminton gear assistant 🏸

I can help you:
- **Answer gear questions**: What is the difference between an attacking and a defensive racket? 4U or 5U?
- **Recommend rackets, shoes and shuttles**: tell me your level and budget and I'll pick some, with links

There are a few example questions below. Click one, or just type. Ask in any language and I'll answer in that language.

This is a public demo of a personal project. Each visit starts a fresh conversation, and nothing is kept when you reload. Code: github.com/ijab/badminton-ai-agent""",
        "examples": [
            "I'm a beginner with a $60 budget. Which racket do you recommend?",
            "What is the difference between an attacking and a defensive racket?",
            "What string tension should a beginner use?",
            "Can I wear running shoes to play badminton?",
            "It's cold indoors in winter. Which shuttle speed should I use?",
        ],
        "name_label": "Your name",
        "name_placeholder": "e.g. alex",
        "name_info": "Used to remember your level, budget and past conversations",
        "name_bad": "A name can only use letters, digits, underscores and hyphens, with no spaces.",
        "start_btn": "Start chatting",
        "chat_label": "Conversation",
        "msg_placeholder": "Type your question and press Enter",
        "send_btn": "Send",
        "refresh_btn": "Refresh",
        "reset_btn": "Clear conversation",
        "examples_label": "**Example questions** (click one to ask it)",
        "new_notice": "📩 You have a new conversation on another device. Click here to see it.",
        "thinking": "⏳ Looking it up, one moment…",
        "no_connect": "⚠️ Cannot reach the assistant service. Start it first: python -m uvicorn server:app --port 8080",
        "too_slow": "⚠️ The assistant took too long. Please try again.",
        "generic_error": "Something went wrong. Please try again in a moment.",
        "history_failed": "Could not load the earlier conversation.",
        "reset_failed": "Cannot reach the assistant service, so nothing was cleared.",
    },
}

T = STRINGS[UI_LANG]
EXAMPLES = T["examples"]


def welcome_for(user_id: str) -> str:
    """演示模式下不显示名字，因为那个名字是随机生成的，给访客看没有意义。"""
    return T["welcome_demo"] if PUBLIC_DEMO else T["welcome"].format(name=user_id)


def call_chat(user_id: str, message: str) -> str:
    """调用 server.py 的 /chat 接口，返回助手的回答。出错时返回给用户看的提示。"""
    try:
        r = httpx.post(f"{SERVER_URL}/chat",
                       json={"user_id": user_id, "message": message},
                       timeout=TIMEOUT)
    except httpx.ConnectError:
        return T["no_connect"]
    except httpx.TimeoutException:
        return T["too_slow"]

    if r.status_code != 200:
        detail = r.json().get("detail", "") if r.headers.get("content-type", "").startswith("application/json") else ""
        return f"⚠️ {detail or T['generic_error']}"
    return r.json()["reply"]


def fetch_turns(user_id: str):
    """从服务器读取这个用户的对话。连不上时返回 None。"""
    try:
        r = httpx.get(f"{SERVER_URL}/history/{user_id}", timeout=10)
        r.raise_for_status()
        return r.json()["turns"]
    except httpx.HTTPError:
        return None


def last_turn_key(turns) -> str:
    """用最后一轮对话的内容当作"记号"。记号变了，说明有新对话。"""
    return json.dumps(turns[-1], ensure_ascii=False) if turns else ""


def load_history(user_id: str):
    """
    欢迎语 + 服务器上保存的对话。
    返回：聊天记录、最后一轮的记号、隐藏"新对话"提示。
    """
    messages = [{"role": "assistant", "content": welcome_for(user_id)}]
    turns = fetch_turns(user_id)
    if turns is None:
        gr.Warning(T["history_failed"])
        turns = []
    for t in turns:
        messages.append({"role": "user", "content": t["user"]})
        messages.append({"role": "assistant", "content": t["assistant"]})
    return messages, last_turn_key(turns), gr.update(visible=False)


def start(name: str):
    """用户输入名字后：检查名字，隐藏登录区，显示聊天区、欢迎语和之前的对话。"""
    name = name.strip()
    if not re.fullmatch(r"[\w\-]{1,64}", name):
        gr.Warning(T["name_bad"])
        return name, gr.update(), gr.update(), [], "", gr.update()
    messages, key, notice = load_history(name)
    return name, gr.update(visible=False), gr.update(visible=True), messages, key, notice


def start_demo():
    """
    演示模式：打开页面就分配一个随机 id，不经过填名字那一步。

    gr.State 是每个浏览器会话各自一份，所以两个访客拿到的是不同的 id，
    各自的对话互相读不到。
    """
    user_id = "guest-" + uuid.uuid4().hex[:12]
    messages = [{"role": "assistant", "content": T["welcome_demo"]}]
    return user_id, messages, "", gr.update(visible=False)


def send(message: str, history: list, user_id: str):
    """发送一条消息。先马上显示用户的话和"思考中"，拿到回答后再替换。"""
    message = message.strip()
    if not message:
        yield "", history, gr.update()
        return
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": T["thinking"]}]
    yield "", history, BUSY

    reply = call_chat(user_id, message)
    history[-1] = {"role": "assistant", "content": reply}
    # 记下服务器上现在的最后一轮（就是自己刚聊的这一轮），之后有变化才算新对话
    turns = fetch_turns(user_id)
    yield "", history, last_turn_key(turns) if turns is not None else ""


def check_new(user_id: str, last_key: str):
    """定时运行：服务器上的最后一轮和自己记的不一样，就显示"有新对话"提示。"""
    if not user_id or last_key == BUSY:
        return gr.update()
    turns = fetch_turns(user_id)
    if turns is None:
        return gr.update()
    return gr.update(visible=last_turn_key(turns) != last_key)


def reset(user_id: str):
    """清空对话记录（档案保留），重新显示欢迎语。"""
    try:
        httpx.post(f"{SERVER_URL}/reset/{user_id}", timeout=10)
    except httpx.HTTPError:
        gr.Warning(T["reset_failed"])
    welcome = [{"role": "assistant", "content": welcome_for(user_id)}]
    return welcome, "", gr.update(visible=False)


# Gradio 5 needs type="messages" to use the {"role", "content"} format.
# Gradio 6 only supports that format and removed the argument, so pass it on 5 only.
GRADIO_MAJOR = int(gr.__version__.split(".")[0])
CHATBOT_KWARGS = {"type": "messages"} if GRADIO_MAJOR < 6 else {}


with gr.Blocks(title=T["title"]) as demo:
    user_id = gr.State("")
    last_key = gr.State("")          # 这个页面看到的最后一轮对话的记号

    gr.Markdown(T["header"])

    # 第一步：输入名字。演示模式下跳过这一步，直接进聊天区。
    with gr.Column(visible=not PUBLIC_DEMO) as login_box:
        name_box = gr.Textbox(label=T["name_label"], placeholder=T["name_placeholder"],
                              info=T["name_info"])
        start_btn = gr.Button(T["start_btn"], variant="primary")

    # 第二步：聊天
    with gr.Column(visible=PUBLIC_DEMO) as chat_box:
        # 另一台设备有新对话时才显示，点一下就刷新
        new_notice = gr.Button(T["new_notice"],
                               variant="primary", visible=False)
        # type="messages" 对应下面各处用的 {"role": ..., "content": ...} 格式。
        # 写出来是为了不依赖 Gradio 不同版本的默认值。
        chatbot = gr.Chatbot(height=480, label=T["chat_label"], **CHATBOT_KWARGS)
        msg = gr.Textbox(placeholder=T["msg_placeholder"], show_label=False)
        with gr.Row():
            send_btn = gr.Button(T["send_btn"], variant="primary")
            # 演示模式下只有自己一个会话，没有别处的新对话要拉，刷新按钮没用。
            refresh_btn = gr.Button(T["refresh_btn"], visible=not PUBLIC_DEMO)
            reset_btn = gr.Button(T["reset_btn"])
        gr.Markdown(T["examples_label"])
        example_btns = [gr.Button(q, size="sm") for q in EXAMPLES]

    # 演示模式下不轮询：每个访客只有自己这一个会话，查不出新东西，白费请求。
    timer = gr.Timer(CHECK_EVERY, active=not PUBLIC_DEMO)

    if PUBLIC_DEMO:
        demo.load(start_demo, outputs=[user_id, chatbot, last_key, new_notice])

    start_outputs = [user_id, login_box, chat_box, chatbot, last_key, new_notice]
    start_btn.click(start, inputs=name_box, outputs=start_outputs)
    name_box.submit(start, inputs=name_box, outputs=start_outputs)

    send_outputs = [msg, chatbot, last_key]
    msg.submit(send, inputs=[msg, chatbot, user_id], outputs=send_outputs)
    send_btn.click(send, inputs=[msg, chatbot, user_id], outputs=send_outputs)
    for btn in example_btns:
        # 按钮上的文字就是问题，直接当作消息发送
        btn.click(send, inputs=[btn, chatbot, user_id], outputs=send_outputs)

    refresh_outputs = [chatbot, last_key, new_notice]
    refresh_btn.click(load_history, inputs=user_id, outputs=refresh_outputs)
    new_notice.click(load_history, inputs=user_id, outputs=refresh_outputs)
    reset_btn.click(reset, inputs=user_id, outputs=refresh_outputs)

    timer.tick(check_new, inputs=[user_id, last_key], outputs=new_notice)


if __name__ == "__main__":
    # server_name="0.0.0.0" 让同一个 Wi-Fi 下的手机也能打开
    demo.launch(server_name="0.0.0.0", server_port=7860)
