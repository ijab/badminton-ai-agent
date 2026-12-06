"""
web_ui.py：羽毛球助手的聊天网页。

安装（只需一次）：
    pip install gradio

启动（要开两个命令行窗口）：
    窗口 1：python -m uvicorn server:app --port 8000      ← 先启动接口
    窗口 2：python web_ui.py                               ← 再启动网页

然后用浏览器打开 http://127.0.0.1:7860
同一个 Wi-Fi 下的手机，打开 http://<这台电脑的IP>:7860 也能用。
"""
import json
import re

import gradio as gr
import httpx

SERVER_URL = "http://127.0.0.1:8000"
TIMEOUT = 120          # 智能体可能要查好几次资料，多等一会儿
CHECK_EVERY = 10       # 每隔几秒检查一次另一台设备有没有新对话
BUSY = "__busy__"      # 自己正在等回答时，暂停检查，免得把自己的新对话当成别人的

WELCOME = """你好，{name}！我是羽毛球装备小助手 🏸

我可以帮你：
- **解答装备问题**：进攻拍和防守拍有什么区别？4U 和 5U 怎么选？
- **推荐球拍、球鞋、球**：告诉我你的水平和预算，我帮你挑，并给出购买链接

下面有几个示例问题，点一下就能问，也可以直接打字。
手机和电脑用同一个名字，就能看到同样的聊天记录。另一台设备上有新对话时，这里会提醒你。"""

EXAMPLES = [
    "我是新手，预算60美元，推荐一支拍子",
    "进攻拍和防守拍有什么区别？",
    "新手球拍拉多少磅？",
    "跑鞋能打羽毛球吗？",
    "冬天室内比较冷，应该用什么球速的球？",
]


def call_chat(user_id: str, message: str) -> str:
    """调用 server.py 的 /chat 接口，返回助手的回答。出错时返回给用户看的提示。"""
    try:
        r = httpx.post(f"{SERVER_URL}/chat",
                       json={"user_id": user_id, "message": message},
                       timeout=TIMEOUT)
    except httpx.ConnectError:
        return "⚠️ 连不上助手服务。请先运行：python -m uvicorn server:app --port 8000"
    except httpx.TimeoutException:
        return "⚠️ 助手想得太久了，请再试一次。"

    if r.status_code != 200:
        detail = r.json().get("detail", "") if r.headers.get("content-type", "").startswith("application/json") else ""
        return f"⚠️ {detail or '助手出了点问题，请稍后再试。'}"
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
    messages = [{"role": "assistant", "content": WELCOME.format(name=user_id)}]
    turns = fetch_turns(user_id)
    if turns is None:
        gr.Warning("没能读取之前的对话。")
        turns = []
    for t in turns:
        messages.append({"role": "user", "content": t["user"]})
        messages.append({"role": "assistant", "content": t["assistant"]})
    return messages, last_turn_key(turns), gr.update(visible=False)


def start(name: str):
    """用户输入名字后：检查名字，隐藏登录区，显示聊天区、欢迎语和之前的对话。"""
    name = name.strip()
    if not re.fullmatch(r"[\w\-]{1,64}", name):
        gr.Warning("名字只能用中文、字母、数字、下划线和横线，不能有空格。")
        return name, gr.update(), gr.update(), [], "", gr.update()
    messages, key, notice = load_history(name)
    return name, gr.update(visible=False), gr.update(visible=True), messages, key, notice


def send(message: str, history: list, user_id: str):
    """发送一条消息。先马上显示用户的话和"思考中"，拿到回答后再替换。"""
    message = message.strip()
    if not message:
        yield "", history, gr.update()
        return
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": "⏳ 正在查资料，请稍等…"}]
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
        gr.Warning("连不上助手服务，没能清空。")
    welcome = [{"role": "assistant", "content": WELCOME.format(name=user_id)}]
    return welcome, "", gr.update(visible=False)


with gr.Blocks(title="羽毛球装备小助手") as demo:
    user_id = gr.State("")
    last_key = gr.State("")          # 这个页面看到的最后一轮对话的记号

    gr.Markdown("# 🏸 羽毛球装备小助手\n新手和初中级球友的装备问答和推荐")

    # 第一步：输入名字
    with gr.Column(visible=True) as login_box:
        name_box = gr.Textbox(label="你的名字", placeholder="例如：xiaowang 或 小王",
                              info="用来记住你的水平、预算和之前聊过的内容")
        start_btn = gr.Button("开始聊天", variant="primary")

    # 第二步：聊天
    with gr.Column(visible=False) as chat_box:
        # 另一台设备有新对话时才显示，点一下就刷新
        new_notice = gr.Button("📩 你在另一台设备上有新的对话，点这里查看",
                               variant="primary", visible=False)
        chatbot = gr.Chatbot(height=480, label="对话")
        msg = gr.Textbox(placeholder="输入你的问题，按回车发送", show_label=False)
        with gr.Row():
            send_btn = gr.Button("发送", variant="primary")
            refresh_btn = gr.Button("刷新")
            reset_btn = gr.Button("清空对话")
        gr.Markdown("**示例问题**（点一下直接提问）")
        example_btns = [gr.Button(q, size="sm") for q in EXAMPLES]

    timer = gr.Timer(CHECK_EVERY)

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
