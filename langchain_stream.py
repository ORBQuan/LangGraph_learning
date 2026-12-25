from langchain_openai import ChatOpenAI
import dotenv, os

dotenv.load_dotenv()

# 通用
llm = ChatOpenAI(
    model=os.getenv("MODEL"),
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

