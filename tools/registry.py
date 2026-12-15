"""
Builds the ToolExecutor with every tool the agent can call.

Both agent implementations use the same registry, so they see the same tool
names and descriptions.
"""
from tools.ask_user import ask_user
from tools.executor import ToolExecutor
from tools.recommend_racket import recommend_racket
from tools.semantic_search import semantic_search
from tools.user_profile import make_save_user_profile
from tools.web_search import web_search


def build_tool_executor(user_id: str = "default"):
    """Register every tool.

    The agent, server.py and run_eval.py all call this, so evaluation exercises
    exactly the tool descriptions the agent runs with. If the two drifted apart the eval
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
