def ask_user(question: str) -> str:
    """
    Ask the user a question in the terminal and return their answer.
    """
    question = question.strip()
    if not question:
        return "错误：问题不能为空。"

    print(f"\n❓ {question}")
    answer = input("你的回答: ").strip()

    if not answer:
        return "用户没有回答。不要编造信息，可以换个方式再问一次，或用 Finish 结束。"
    return f"用户回答：{answer}"