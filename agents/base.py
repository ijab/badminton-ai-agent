import re
import json
from dataclasses import dataclass
from typing import Literal
from abc import ABC, abstractmethod
from llm.llm_client import LLMClient
from tools.executor import ToolExecutor
from agents.conversation_store import load_conversation
from tools.user_profile import load_user_profile
from agents.prompts import REACT_PROMPT_TEMPLATE

ReplyKind = Literal["answer", "question", "failed"]

@dataclass
class AgentReply:
    text: str
    # "answer":   the final answer
    # "question": the agent is asking the user something; the next message is the reply
    # "failed":   the agent gave up (no LLM response, or ran out of steps); text is an apology
    kind: ReplyKind

class BaseReActAgent(ABC):
    def __init__(self, llm_client: LLMClient, tool_executor: ToolExecutor, max_steps: int = 10, user_id: str = "default"):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.user_id = user_id

        self.conversation = load_conversation(user_id)
        self._load_user_profile()

    @abstractmethod
    def respond(self, message: str) -> AgentReply:
        pass 

    def format_prompt(self, profile: str, conversation: str, question: str, language: str, history: str) -> str:
        tools_desc = self.tool_executor.getAvailableTools()    
        
        prompt = REACT_PROMPT_TEMPLATE.format(tools=tools_desc, profile=profile, 
                                                conversation=conversation, question=question, language=language, history=history)
        return prompt
        
    def _load_user_profile(self):
        self.profile = load_user_profile(self.user_id)
        self.profile_str = json.dumps(self.profile, ensure_ascii=False) if self.profile else "（暂无，用户还没提供水平、预算等信息）"
    

def parse_output(text: str) -> tuple:
    # Thought: runs until "Action:" or end of text
    thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
    # Action: runs until the next "Thought:" / "Observation:" or end of text
    # (stops the model inventing its own observations in the same reply)
    action_match = re.search(r"Action:\s*(.*?)(?=\s*(?:Thought|Observation):|$)", text, re.DOTALL)
    thought = thought_match.group(1).strip() if thought_match else None
    action = action_match.group(1).strip() if action_match else None
    return thought, action

def parse_action(action_text: str) -> tuple:
    match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
    return (match.group(1), match.group(2)) if match else (None, None)

def parse_action_input(action_text: str) -> str:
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

def answer_language(question: str) -> str:
    """Decide the reply language from the latest question only."""
    return "中文" if re.search(r"[\u4e00-\u9fff]", question) else "英文"