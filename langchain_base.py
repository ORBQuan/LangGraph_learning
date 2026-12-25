from langchain_openai import ChatOpenAI
import dotenv, os

dotenv.load_dotenv()

# 通用
llm = ChatOpenAI(
    model=os.getenv("MODEL"),
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

# 模型与消息
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 返回AIMessage类的一个对象
response = llm.invoke([
    # SystemMessage 给模型设定人设/规则
    SystemMessage(content="你是一个AI老师, 请简要回答"),

    # HumanMessage 用户输入
    HumanMessage(content="什么是神经网络")

])

print(response.content) #字符串
print(type(response))