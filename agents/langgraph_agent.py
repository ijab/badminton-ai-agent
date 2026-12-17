from agents.base import (ReplyKind, AgentReply, BaseReActAgent, answer_language,
                         parse_action, parse_action_input, parse_output)
from agents.conversation_store import save_conversation
from observability.trace_log import trace, log_error

from typing import TypedDict, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

_CHECKPOINTER = InMemorySaver()

# State
class BadmintonAgentState(TypedDict):
    question: str
    language: str
    step: int
    prompt: str
    profile_str: str
    history: list[str]
    conversation: list
    thought: str | None
    action: str | None
    tool_name: str | None
    tool_input: str | None
    raw_output: str | None
    reply_text: str | None
    reply_kind: ReplyKind | None

# Graph topology:
# START → start_turn → prepare_prompt → call_llm → parse_output → (路由)
#   ->route_after_parse->路由(conditional, checked in this order)：
#       raw_output 为空（LLM 没返回）    → max_steps_fallback
#       Action 是 Finish[...]           → finalize_answer
#       Action 是 AskUser[...]          → handle_ask_user
#       step >= max_steps               → max_steps_fallback（后面的分支都要再回到 LLM，所以在这里拦住）
#       没有 Action                     → prepare_prompt
#       其他工具                        → call_tool

class LangGraphReActAgent(BaseReActAgent):
    def __init__(self, llm_client, tool_executor, max_steps = 10, user_id = "default"):
        super().__init__(llm_client, tool_executor, max_steps, user_id)

        self.graph = self._build_graph()

        # LangGraph stops a run after 25 super-steps by default and raises
        # GraphRecursionError. One tool step here passes through 4 nodes
        # (prepare_prompt -> call_llm -> parse_output -> call_tool), so the
        # default would cut the run off around step 6, before max_steps applies.
        # Set the limit from max_steps, with room for start_turn, handle_ask_user
        # and finalize_answer, so our own step check always fires first and
        # routes to max_steps_fallback. This limit is only a safety net.
        self.config = {
            "configurable": {"thread_id": self.user_id},
            "recursion_limit": self.max_steps * 4 + 10
        }

    def respond(self, message) -> AgentReply:
        snapshot = self.graph.get_state(self.config)
        if snapshot.interrupts:                  # 图停在interrupts上，说明正在等回答
            result = self.graph.invoke(Command(resume=message), self.config, version="v2")
        else:
            result = self.graph.invoke({"question": message}, self.config, version="v2")

        if result.interrupts:              # 又停下来了：这次的回复是一个追问
            ask = result.interrupts[0].value
            # 在图外面保存对话、写 trace（和 manual 版 AskUser 分支做的一样）
            self.conversation.append((message, ask))
            save_conversation(self.user_id, self.conversation)
            trace(user=self.user_id, question=message, asked_user=ask)
            print(f"❓ 向用户提问: {ask}")
            return AgentReply(ask, "question")

        state = result.value

        final_answer = state["reply_text"]

        if state["reply_kind"] == "answer":
            self.conversation.append((message, final_answer))
            save_conversation(self.user_id, self.conversation)

            trace(question=message, step=state["step"], thought=state["thought"],
                    action=state["action"], **{"final answer": final_answer})

        return AgentReply(final_answer, state["reply_kind"])

    def _build_graph(self):
        builder = StateGraph(BadmintonAgentState)

        # add nodes
        builder.add_node("start_turn", self._start_turn)
        builder.add_node("prepare_prompt", self._prepare_prompt)
        builder.add_node("call_llm", self._call_llm)
        builder.add_node("parse_output", self._parse_output)
        builder.add_node("call_tool", self._call_tool)
        builder.add_node("handle_ask_user", self._handle_ask_user)
        builder.add_node("finalize_answer", self._finalize_answer)
        builder.add_node("max_steps_fallback", self._max_steps_fallback)

        # add edges
        builder.add_edge(START, "start_turn")
        builder.add_edge("start_turn", "prepare_prompt")
        builder.add_edge("prepare_prompt", "call_llm")
        builder.add_edge("call_llm", "parse_output")

        builder.add_conditional_edges("parse_output", self._route_after_parse, ["call_tool", "handle_ask_user", "prepare_prompt", "finalize_answer", "max_steps_fallback"])

        builder.add_edge("call_tool", "prepare_prompt")
        builder.add_edge("handle_ask_user", "prepare_prompt")

        builder.add_edge("finalize_answer", END)
        builder.add_edge("max_steps_fallback", END)
        
        graph = builder.compile(checkpointer=_CHECKPOINTER)
        return graph

    # start define nodes
    def _start_turn(self, state: BadmintonAgentState):
        # initialize history, step, langauge, etc.
        return {"history": [], "step": 0, "conversation": self.conversation[-3:],
                "action": None, "thought": None, "raw_output": None, "reply_text": None, "reply_kind": None,
                "tool_name": None, "tool_input": None,
            "language": answer_language(state["question"]),
            "profile_str": self.profile_str}

    def _prepare_prompt(self, state: BadmintonAgentState):
        question = state["question"]
        history_str = "\n".join(state["history"])
        conversation_str = "\n".join(f"用户: {q}\n助手: {a}" for q, a in state["conversation"]) or "（无）"
        language = state["language"]
        profile_str = state["profile_str"]

        prompt = self.format_prompt(profile=profile_str, 
                                        conversation=conversation_str, question=question, language=language, history=history_str)

        return {"prompt": prompt}

    def _call_llm(self, state: BadmintonAgentState):
        step = state["step"] + 1

        messages = [{"role": "user", "content": state["prompt"]}]

        response_text = self.llm_client.think(messages=messages)
        if not response_text:
            log_error(state["question"], step, "LLM未能返回有效响应", response_text)
            print("错误：LLM未能返回有效响应。")

        return {"raw_output": response_text, "step": step}

    def _parse_output(self, state: BadmintonAgentState):
        response_text = state["raw_output"]
        thought = action = None
        tool_name = tool_input = None

        if not response_text: return {"thought": thought, "action": action, "tool_name": tool_name, "tool_input": tool_input}

        question = state["question"]
        history = state["history"]
        thought, action = parse_output(response_text)
        if thought: print(f"🤔 思考: {thought}")

        if action:
            if not action.startswith("Finish"):
                tool_name, tool_input = parse_action(action)
                if not tool_name or not tool_input:
                    history = history + ["Observation: 无效的Action格式，请检查。"]
                    action = None
                    tool_name = tool_input = None
        else: 
            log_error(question, state["step"], "未能解析出有效的Action", response_text)
            print("警告：未能解析出有效的Action，让模型重试。")
            if thought:
                history = history + [f"Thought: {thought}"]
            history = history + ["Observation: 格式错误：你没有输出 Action。"
                            "如果回答已经准备好，请输出 Action: Finish[完整回答]，把型号、价格和链接都写进去。"]

        return {"thought": thought, "action": action, "history": history, "tool_name": tool_name, "tool_input": tool_input}

    def _call_tool(self, state: BadmintonAgentState):
        tool_name, tool_input = state["tool_name"], state["tool_input"]
        question, current_step, thought, action = state["question"], state["step"], state["thought"], state["action"]

        print(f"🎬 行动: {tool_name}[{tool_input}]")
        tool_function = self.tool_executor.getTool(tool_name)
        observation = tool_function(tool_input) if tool_function else f"错误：未找到名为 '{tool_name}' 的工具。"

        trace(question=question, step=current_step, thought=thought,
                action=action, observation=observation)

        profile_str = None
        if tool_name == "SaveUserProfile":
            self._load_user_profile()
            profile_str = self.profile_str

        
        print(f"👀 观察: {observation}")
        history = state["history"]
        history = history + [f"Action: {action}", f"Observation: {observation}"]

        output = {"history": history}
        if profile_str:
            output["profile_str"] = profile_str

        return output

    def _handle_ask_user(self, state: BadmintonAgentState):
        answer = interrupt(state["tool_input"])

        history = state["history"] + [f"Action: {state['action']}",
                                    f"Observation: 用户回答：{answer}"]

        trace(user=self.user_id, question=state["question"], step=state["step"],
                        thought=state["thought"], action=state["action"], asked_user=state["tool_input"], user_answer=answer)
        
        return {"history": history}

    def _route_after_parse(self, state: BadmintonAgentState) -> Literal[
        "prepare_prompt", "call_tool", "handle_ask_user", "finalize_answer", "max_steps_fallback"]:

        if not state["raw_output"]: return "max_steps_fallback"

        if state["action"] and state["action"].startswith("Finish"): return "finalize_answer"

        if state["tool_name"] == "AskUser": return "handle_ask_user"

        if state["step"] >= self.max_steps: return "max_steps_fallback"

        if not state["action"]: return "prepare_prompt"  # retry

        if state["tool_name"] and state["tool_input"]: return "call_tool"

        raise ValueError(f"route_after_parse: unexpected state, action={state['action']!r}, tool_name={state['tool_name']!r}")

    def _finalize_answer(self, state: BadmintonAgentState):
        # Finish: pull out the final answer and stop
        final_answer = parse_action_input(state["action"])

        print(f"🎉 最终答案: {final_answer}")
        return {"reply_text": final_answer, "reply_kind": "answer"}

    def _max_steps_fallback(self, state: BadmintonAgentState):
        language = state["language"]

        if not state["raw_output"]:
            print("流程终止：LLM 未能返回有效响应。")
        else:
            print(f"流程终止：已达到最大步数 {self.max_steps}。")
            log_error(state["question"], state["step"], "已达到最大步数", state["raw_output"])

        if language == "中文":
            can_not_solve_answer = "抱歉，这个问题我没能处理完，请换个说法再问一次。"
        else:
            can_not_solve_answer = "Sorry, I couldn't finish answering this. Please try asking another way."

        return {"reply_text": can_not_solve_answer, "reply_kind": "failed"}