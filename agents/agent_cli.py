from llm.llm_client import LLMClient
from agents.manual_agent import ManualReActAgent
from tools.registry import build_tool_executor


if __name__ == '__main__':
    user_id = input("请输入你的名字（直接回车就用 default）: ").strip() or "default"

    llm = LLMClient()
    tool_executor = build_tool_executor(user_id)
    agent = ManualReActAgent(llm_client=llm, tool_executor=tool_executor, user_id=user_id)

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
