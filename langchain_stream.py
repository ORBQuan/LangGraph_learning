from langchain_openai import ChatOpenAI
import dotenv, os

dotenv.load_dotenv()

# 通用
llm = ChatOpenAI(
    model=os.getenv("MODEL"),
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

# 流式
for chunk in llm.stream("用三句话介绍asyncio"):
    # end=""：打印结束后不换行。
    # flush=True：立即将输出缓冲区中的内容显示出来。
    # 适用于大模型的流式输出
    print(chunk.content, end="", flush=True)

# 批量: 多条输入并行请求
results = llm.batch(["1+1=?", "2+2=?", "3+3=?"])
for r in results:
    print(r.content)