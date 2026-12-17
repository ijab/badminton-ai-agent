from agents.base import BaseReActAgent

def create_agent(impl: str = "manual", **kwargs) -> BaseReActAgent:
    if impl == "manual":
        from agents.manual_agent import ManualReActAgent
        return ManualReActAgent(**kwargs)
    if impl == "langgraph":
        from agents.langgraph_agent import LangGraphReActAgent
        return LangGraphReActAgent(**kwargs)
    raise ValueError(f"Unknown agent impl: {impl}")