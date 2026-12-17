import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict

# 加载 .env 文件中的环境变量
load_dotenv()

class LLMClient:
    """
    它用于调用任何兼容OpenAI接口的服务，并默认使用流式响应。
    """
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        """
        初始化客户端。优先使用传入参数，如果未提供，则从环境变量加载。
        """
        self.model = model or os.getenv("LLM_MODEL_ID")
        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))
        
        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")

        self.client = OpenAI(api_key=apiKey, base_url=baseUrl, timeout=timeout)

    def think(self, messages: List[Dict[str, str]], temperature: float = 0) -> str:
        """
        调用大语言模型进行思考，并返回其响应。
        如果返回空内容（比如 Gemini 的 malformed_response），用稍高的 temperature 重试一次。
        """
        messages[-1]["content"] += " /no_think"      # 关闭思考模式
        text = self._call_once(messages, temperature)
        if not text:
            print("🔁 LLM 返回空内容，用 temperature=0.3 重试一次")
            text = self._call_once(messages, 0.3)
        return text
    
    def _call_once(self, messages: List[Dict[str, str]], temperature: float = 0) -> str | None:
        print(f"🧠 正在调用 {self.model} 模型...")
        try:
            extra = {"reasoning_effort": "none"} if "localhost" in str(self.client.base_url) else {}
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
                stop=["Observation:"],
                max_tokens=1024,
                extra_body=extra   # 关闭 qwen3 的思考
            )
            
            # 处理流式响应
            print("✅ 大语言模型响应成功:")
            collected_content = []
            finish_reason = None
            for chunk in response:
                if not chunk.choices:
                    continue
                if chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason
                delta = chunk.choices[0].delta
                # 3. 如果模型还在思考，打一个点，让你知道它没卡住
                if getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None):
                    print(".", end="", flush=True)
                    continue
                content = delta.content or ""
                print(content, end="", flush=True)
                collected_content.append(content)
            print()  # 在流式输出结束后换行

            text = "".join(collected_content)
            if not text:
                print(f"⚠️ LLM 返回空内容，finish_reason={finish_reason}")

            return text

        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            return None

# --- 客户端使用示例 ---
if __name__ == '__main__':
    try:
        llmClient = LLMClient()
        
        exampleMessages = [
            {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": "写一个快速排序算法"}
        ]
        
        print("--- 调用LLM ---")
        responseText = llmClient.think(exampleMessages)
        if responseText:
            print("\n\n--- 完整模型响应 ---")
            print(responseText)

    except ValueError as e:
        print(e)