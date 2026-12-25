from openai import OpenAI
from langchain_openai import ChatOpenAI
import dotenv, os

dotenv.load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL")
)

response = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[
        {            
            "role": "system",
            "content": "请简单介绍一下你自己"
        }
    ]
)

print(response.choices[0].message.content)


