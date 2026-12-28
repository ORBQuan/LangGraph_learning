from langchain_openai import ChatOpenAI
import dotenv, os

dotenv.load_dotenv()

# 通用
llm = ChatOpenAI(
    model=os.getenv("MODEL"),
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

from langchain_core.tools import tool
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b

@tool 
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"{city}: 晴, 25°C"

llm_with_tools = llm.bind_tools([add, get_weather])

response = llm_with_tools.invoke("帮我计算323423加上97897")
print(response.content)
print(response.tool_calls)