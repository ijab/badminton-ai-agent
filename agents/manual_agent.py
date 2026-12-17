from agents.base import (AgentReply, BaseReActAgent, answer_language,
                         parse_action, parse_action_input, parse_output)
from agents.conversation_store import save_conversation
from observability.trace_log import trace, log_error

class ManualReActAgent(BaseReActAgent):
    def __init__(self, llm_client, tool_executor, max_steps = 10, user_id = "default"):
        super().__init__(llm_client, tool_executor, max_steps, user_id)

        self.history = []

    def respond(self, question: str) -> AgentReply:
        self.history = []
        current_step = 0
        language = answer_language(question)

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")

            messages = self._prepare_prompt(question)

            response_text = self.llm_client.think(messages=messages)
            if not response_text:
                log_error(question, current_step, "LLM未能返回有效响应", response_text)
                print("错误：LLM未能返回有效响应。"); break

            thought, action = parse_output(response_text)
            if thought: print(f"🤔 思考: {thought}")
            if not action: 
                log_error(question, current_step, "未能解析出有效的Action", response_text)
                print("警告：未能解析出有效的Action，让模型重试。")
                if thought:
                    self.history.append(f"Thought: {thought}")
                self.history.append("Observation: 格式错误：你没有输出 Action。"
                                "如果回答已经准备好，请输出 Action: Finish[完整回答]，把型号、价格和链接都写进去。")
                continue
            
            if action.startswith("Finish"):
                # Finish: pull out the final answer and stop
                final_answer = parse_action_input(action)

                self.conversation.append((question, final_answer))
                save_conversation(self.user_id, self.conversation)

                trace(question=question, step=current_step, thought=thought,
                        action=action, **{"final answer": final_answer})

                print(f"🎉 最终答案: {final_answer}")
                return AgentReply(final_answer, "answer")
            
            tool_name, tool_input = parse_action(action)
            if not tool_name or not tool_input:
                self.history.append("Observation: 无效的Action格式，请检查。"); continue

            if tool_name == "AskUser":
                # Do not block for input here: return the question as this turn's reply, and the
                # user's next message is the answer. This is what lets the agent run behind HTTP.
                self.conversation.append((question, tool_input))
                save_conversation(self.user_id, self.conversation)
                trace(user=self.user_id, question=question, step=current_step,
                        thought=thought, action=action, asked_user=tool_input)
                print(f"❓ 向用户提问: {tool_input}")
                return AgentReply(tool_input, "question")
            
            print(f"🎬 行动: {tool_name}[{tool_input}]")
            tool_function = self.tool_executor.getTool(tool_name)
            observation = tool_function(tool_input) if tool_function else f"错误：未找到名为 '{tool_name}' 的工具。"

            trace(question=question, step=current_step, thought=thought,
                    action=action, observation=observation)

            if tool_name == "SaveUserProfile":
                self._load_user_profile()
            
            print(f"👀 观察: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        print("已达到最大步数，流程终止。")
        log_error(question, current_step, "已达到最大步数", response_text)

        if language == "中文":
            can_not_solve_answer = "抱歉，这个问题我没能处理完，请换个说法再问一次。"
        else:
            can_not_solve_answer = "Sorry, I couldn't finish answering this. Please try asking another way."
        return AgentReply(can_not_solve_answer, "failed")

    def _prepare_prompt(self, question: str) -> list[dict]:
        history_str = "\n".join(self.history)
        recent_conversation = self.conversation[-3:]
        conversation_str = "\n".join(f"用户: {q}\n助手: {a}" for q, a in recent_conversation) or "（无）"
        language = answer_language(question)
        prompt = self.format_prompt(profile=self.profile_str, 
                                              conversation=conversation_str, question=question, language=language, history=history_str)

        return [{"role": "user", "content": prompt}]