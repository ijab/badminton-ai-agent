import os

from llm.llm_client import LLMClient
from agents.factory import create_agent
from tools.registry import build_tool_executor


if __name__ == '__main__':
    user_id = input("请输入你的名字（直接回车就用 default）: ").strip() or "default"

    llm = LLMClient()
    tool_executor = build_tool_executor(user_id)
    agent_impl = os.getenv("AGENT_IMPL", "manual")
    agent = create_agent(agent_impl, llm_client=llm, tool_executor=tool_executor, user_id=user_id)
    print(f"使用 {agent_impl} 版本的 agent")

    # Sample questions to paste into the prompt below:
    #   我是新手，预算 60 美元，喜欢杀球，推荐一支拍子
    #   我需要买一支羽毛球拍
    #   我是新手，买鹅毛球还是鸭毛球？

    print("🏸 羽毛球助手已启动。输入问题开始对话，输入 q 退出。")
    while True:
        try:
            question = input("\n你: ").strip()
        except (KeyboardInterrupt, EOFError):   # Ctrl+C or window closed
            print("\n再见！")
            break

        if not question:                        # skip empty input
            continue
        if question.lower() in ("q", "quit", "exit", "退出"):
            print("再见！")
            break

        response = agent.respond(question)
        print(f"\n🏸 助手: {response.text}")
