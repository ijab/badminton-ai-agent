import re
import json
import time
from llm.llm_client import LLMClient
from tools.executor import ToolExecutor
from tools.recommend_racket import recommend_racket
from tools.ask_user import ask_user
from tools.semantic_search import semantic_search
from tools.user_profile import load_user_profile, make_save_user_profile
from tools.web_search import web_search
from agents.conversation_store import load_conversation, save_conversation
from config import TRACE_FILE

# The prompt the agent rebuilds on every step. Rules 13 and 18 in particular
# exist because evaluation caught the model getting those cases wrong.
REACT_PROMPT_TEMPLATE = """
# 角色
你是一个羽毛球装备助手，帮助新手了解和选购球拍、球鞋和羽毛球。

# 规则
1. 回答装备概念问题前，先用 SearchKnowledge 查知识库。查不到就说不确定，不要编造。
2. 推荐球拍优先用 RecommendRacket。它返回了 2 个以上合适的选择，就不用再上网搜索。推荐球拍时，先给出最合适的一支，如果工具还返回了其他选择，可以简短列出作为备选。
3. 用户说出自己的水平、预算或打法时，第一步先调用 SaveUserProfile 保存，然后再做其他事（比如 RecommendRacket）。档案里已经有相同的信息就不用再存。
4. 推荐前先看「用户档案」部分。档案里已有的信息直接使用，不要再问。
5. 只有在推荐球拍时，如果档案和用户的问题里都没有水平或预算，才用 AskUser 询问，用 AskUser 询问，不要猜。
6. 用户提到受伤或疼痛时，建议咨询医生或专业教练，不给医疗建议。
7. 工具返回「没有找到」时，如实告诉用户，不要自己推荐其他型号或价格。
8. AskUser 只在推荐球拍缺少水平或预算时用。同一个问题不要重复问；用户没回答，就根据已有信息回答。
9. 档案只能保存水平、预算和打法。只有 SaveUserProfile 调用成功后，才能说"已保存""已记录""记住了"。用户要求记住其他信息（如鞋码），如实说明目前记不了。
10. 推荐球鞋时先查「球鞋」，推荐球时先查「球速」。
11. 型号、价格和网址只能来自 RecommendRacket 或 WebSearch 的结果，不要自己编写网址。搜索结果和知识库冲突时，以知识库为准。
12. 同一个搜索词不要重复搜。没找到就换一个更具体的关键词。
13. 用户重复问同一个问题时，照常重新回答，不要说"您已经得到了推荐"。可以参考之前的回答，但要重新查知识库和搜索。
14. 用户说「推荐一种羽毛球」「买羽毛球」时，指的是球本身，不是球鞋或球拍。
15. 推荐球鞋前，先确认用户需要男款还是女款（档案里有就不用问）。搜索词里加上 men's 或 women's。
16. 推荐时给出 2–3 个具体型号，每个都附上价格和链接，链接只能用工具结果里出现过的；工具没给链接就不写链接。不要推荐商店分类页或系列名。可以推荐美国、加拿大、中国、日本的商店，价格要写明币种（USD、CAD、CNY、JPY）。只有推荐美国以外的商店（加拿大、中国、日本）时，才提醒用户注意运费、送货时间和关税。找不到足够的选择，就在回答里说明原因。
17. 用户点名问某支球拍或球鞋时，用 WebSearch 查它的情况（适合水平、价格），再判断适不适合用户。
18. 如果「之前的对话」里最后一轮是你在向用户提问，用户这次说的话就是对那个问题的回答。结合之前的问题继续完成任务，不要重新开始。
19. 用用户提问的语言回答。用户用英文问，Finish 里就全部用英文写；用中文问就用中文。知识库和工具返回的是中文，需要时自己翻译成用户的语言，不要原样照搬中文，也不要中英混写。AskUser 的问题同样用用户的语言。用哪种语言，以「当前问题」标题里写的为准。这条只管给用户看的内容；Thought 和 Action 本身始终用中文。

# 可用工具
{tools}

# 回复格式
每次只输出一个 Thought 和一个 Action，然后停下，等待工具结果：

Thought: 你的思考过程，只写一两句话，说明下一步要做什么。不要在这里写给用户的回答。
Action: 必须是以下格式之一：
- `{{tool_name}}[{{tool_input}}]`：调用一个工具。
- `Finish[给用户的完整回答]`：信息足够时，给出最终答案。用户只能看到 Finish 里的内容，所以型号、价格、链接和提醒都要完整写在 Finish 里，不要只写一句总结。

# 用户档案
{profile}

# 之前的对话
{conversation}

# 当前问题（Finish 用{language}回答）
{question}

# 本题已执行的步骤
{history}
"""

class ReActAgent:
    def __init__(self, llm_client: LLMClient, tool_executor: ToolExecutor, max_steps: int = 10, user_id: str = "default"):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.user_id = user_id
        self.history = []
        self.conversation = load_conversation(user_id)
        self._load_user_profile()
        self.asked_user = False      # did this turn end by asking the user something?
        self.last_question = ""

    def run(self, question: str):
        self.history = []
        self.asked_user = False
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")

            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            recent_conversation = self.conversation[-3:]
            conversation_str = "\n".join(f"用户: {q}\n助手: {a}" for q, a in recent_conversation) or "（无）"
            language = self._answer_language(question)
            prompt = REACT_PROMPT_TEMPLATE.format(tools=tools_desc, profile=self.profile_str , conversation=conversation_str, question=question, language=language, history=history_str)

            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)
            if not response_text:
                self._log_error(question, current_step, "LLM未能返回有效响应", response_text)
                print("错误：LLM未能返回有效响应。"); break

            thought, action = self._parse_output(response_text)
            if thought: print(f"🤔 思考: {thought}")
            if not action: 
                self._log_error(question, current_step, "未能解析出有效的Action", response_text)
                print("警告：未能解析出有效的Action，让模型重试。")
                if thought:
                    self.history.append(f"Thought: {thought}")
                self.history.append("Observation: 格式错误：你没有输出 Action。"
                                "如果回答已经准备好，请输出 Action: Finish[完整回答]，把型号、价格和链接都写进去。")
                continue
            
            if action.startswith("Finish"):
                # Finish: pull out the final answer and stop
                final_answer = self._parse_action_input(action)

                self.conversation.append((question, final_answer))
                save_conversation(self.user_id, self.conversation)

                # ---- trace log ----
                with open(TRACE_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "question": question,
                        "step": current_step,
                        "thought": thought,
                        "action": action,
                        "final answer": final_answer,
                    }, ensure_ascii=False) + "\n")
                # ---- end trace log ----

                print(f"🎉 最终答案: {final_answer}")
                return final_answer
            
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                self.history.append("Observation: 无效的Action格式，请检查。"); continue

            if tool_name == "AskUser":
                # Do not block for input here: return the question as this turn's reply, and the
                # user's next message is the answer. This is what lets the agent run behind HTTP.
                self.asked_user = True
                self.last_question = tool_input
                self.conversation.append((question, tool_input))
                save_conversation(self.user_id, self.conversation)
                with open(TRACE_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "user": self.user_id,
                        "question": question,
                        "step": current_step,
                        "thought": thought,
                        "action": action,
                        "asked_user": tool_input,
                    }, ensure_ascii=False) + "\n")
                print(f"❓ 向用户提问: {tool_input}")
                return tool_input
            
            print(f"🎬 行动: {tool_name}[{tool_input}]")
            tool_function = self.tool_executor.getTool(tool_name)
            observation = tool_function(tool_input) if tool_function else f"错误：未找到名为 '{tool_name}' 的工具。"

            # ---- trace log ----
            with open(TRACE_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "question": question,
                    "step": current_step,
                    "thought": thought,
                    "action": action,
                    "observation": observation,
                }, ensure_ascii=False) + "\n")
            # ---- end trace log ----

            if tool_name == "SaveUserProfile":
                self._load_user_profile()
            
            print(f"👀 观察: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        print("已达到最大步数，流程终止。")
        return None

    def _load_user_profile(self):
        self.profile = load_user_profile(self.user_id)
        self.profile_str = json.dumps(self.profile, ensure_ascii=False) if self.profile else "（暂无，用户还没提供水平、预算等信息）"
    
    def _parse_output(self, text: str):
        # Thought: runs until "Action:" or end of text
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        # Action: runs until the next "Thought:" / "Observation:" or end of text
        # (stops the model inventing its own observations in the same reply)
        action_match = re.search(r"Action:\s*(.*?)(?=\s*(?:Thought|Observation):|$)", text, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        return (match.group(1), match.group(2)) if match else (None, None)

    def _parse_action_input(self, action_text: str):
        """
        Take the text inside Action: Name[...].

        The model sometimes leaves off the closing "]" (or its output gets cut off),
        so the "]" is optional. Don't search for the last "]" in the text instead:
        a Finish answer can contain markdown links like [name](url), and without the
        closing "]" that would cut the answer off at the last link.
        """
        match = re.match(r"\w+\[(.*)", action_text, re.DOTALL)
        if not match:
            return ""
        body = match.group(1).rstrip()
        if body.endswith("]"):
            body = body[:-1]
        return body

    def _answer_language(self, question: str) -> str:
        """Decide the reply language from the latest question only."""
        return "中文" if re.search(r"[\u4e00-\u9fff]", question) else "英文"

    def _log_error(self, question, step, error, raw):
        with open(TRACE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "question": question,
                "step": step,
                "error": error,
                "raw": raw,        # the model's raw output, to see what it actually said
            }, ensure_ascii=False) + "\n")

def build_tool_executor(user_id: str = "default"):
    """Register every tool.

    agents/react_agent.py and run_eval.py both call this, so evaluation exercises exactly the
    tool descriptions the agent runs with. If the two drifted apart the eval
    scores would stop meaning anything.
    """
    tool_executor = ToolExecutor()
    

    tool_executor.registerTool(
        "WebSearch",
        "上网搜索羽毛球装备的型号、价格和购买链接（美国，加拿大，中国，日本市场）。"
        "用英文搜索词，例如：WebSearch[beginner badminton shoes wide feet under $80]。"
        "先查知识库得到选购标准，再按标准搜索。",
        web_search,
    )
    tool_executor.registerTool(
        "RecommendRacket",
        '按条件推荐羽毛球拍。参数必须是 JSON，例如 '
        '{"level": "beginner", "budget": 60, "style": "attack"}。'
        'level: beginner/intermediate/advanced；budget: 美元数字；'
        'style: attack/defense/balanced，可省略。'
        '用户没说水平或预算时，不要猜，先问用户。',
        recommend_racket,
    )
    tool_executor.registerTool(
        "AskUser",
        "向用户提问。缺少必要信息（如水平、预算）时使用，不要自己猜。"
        "一次只问一到两个问题，例如：AskUser[你的水平是新手还是进阶？预算大约多少美元？]",
        ask_user,
    )
    tool_executor.registerTool(
        "SearchKnowledge",
       "查询羽毛球装备知识（球拍参数、球鞋、球）。用具体关键词查询，不要只用「羽毛球」这个词，"
       "因为它同时指运动和球本身。例如：球拍用 进攻拍、拉线磅数、4U；"
       "球鞋用 球鞋、跑鞋、尺码；球本身用 球速、毛片球、尼龙球、鹅毛。"
       "回答概念问题前必须先查，查不到就说不确定。",
        semantic_search,
    )
    tool_executor.registerTool(
        "SaveUserProfile",
        "保存用户的羽毛球个人档案。参数必须是 JSON，例如 "
        'SaveUserProfile[{"level": "beginner", "budget": 60, "style": "attack"}]。'
        "档案只能保存 level、budget、style 三项。",        
        make_save_user_profile(user_id),
    )
    return tool_executor


if __name__ == '__main__':
    user_id = input("请输入你的名字（直接回车就用 default）: ").strip() or "default"

    llm = LLMClient()
    tool_executor = build_tool_executor(user_id)
    agent = ReActAgent(llm_client=llm, tool_executor=tool_executor, user_id=user_id)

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

        answer = agent.run(question)
        if answer:
            print(f"\n🏸 助手: {answer}")
        else:
            print("\n🏸 助手: 抱歉，这个问题我没能完成，可以换个问法再试试。")
