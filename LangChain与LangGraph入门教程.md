# LangChain 与 LangGraph 实战入门教程

> 适用版本：LangChain 0.3.x / LangGraph 0.2+（Python 3.10+）
> 示例沿用 `python_study/.env` 里的环境变量约定：`MODEL`、`API_KEY`、`BASE_URL`
> 所有代码片段都可以直接放进 `.py` 文件运行（前提是已按第 1 节装好依赖、配好 `.env`）

---

## 0. 全景：两者是什么关系

一句话：

- **LangChain** = 组件库，解决「**和模型说一句话**」的问题：接模型、写提示词、解析输出、绑工具、做检索。
- **LangGraph** = 编排框架，解决「**多次调用怎么串起来**」的问题：有状态、能分支、能循环、能断点续跑。

```
LangGraph（流程层）          StateGraph / 节点 / 边 / 状态 / 检查点
      │  节点里调用
      ▼
LangChain（组件层）          ChatOpenAI / PromptTemplate / Tool / Retriever / Parser
      │  底层
      ▼
OpenAI 兼容 API（或其它模型供应商）
```

你的 `langchain_study.py` 就是「用 LangGraph 的 StateGraph 编排，节点里调用 LangChain 的 ChatOpenAI」的典型结构。

---

## 1. 环境准备

```bash
pip install langchain langchain-openai langgraph python-dotenv
```

`.env`（注意不要提交到 git）：

```dotenv
MODEL=你的模型名
API_KEY=你的密钥
BASE_URL=你的接口地址（OpenAI 官方可省略，用第三方中转必须填）
```

统一的初始化代码（全文复用）：

```python
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("MODEL"),
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
```

---

## 2. LangChain 基础

### 2.1 模型与消息

`llm.invoke()` 接收字符串或**消息列表**，返回一个 `AIMessage`，文本在 `.content` 里：

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

resp = llm.invoke([
    SystemMessage(content="你是一个 Python 老师，回答要简短。"),
    HumanMessage(content="什么是 GIL？"),
])
print(resp.content)          # 字符串
print(type(resp))            # <class 'langchain_core.messages.ai.AIMessage'>
```

四种核心消息：

| 消息类型 | 角色 | 用途 |
|---|---|---|
| `SystemMessage` | system | 给模型设定人设 / 规则 |
| `HumanMessage` | user | 用户输入 |
| `AIMessage` | assistant | 模型回复（工具调用时带 `tool_calls`） |
| `ToolMessage` | tool | 工具执行结果回传给模型 |

> 也可以偷懒用 OpenAI 风格的字典，效果一样：
> `llm.invoke([{"role": "user", "content": "你好"}])`
>
> 注意：`resp.content` 在部分供应商/新版本里可能不是 `str` 而是内容块列表，稳妥写法：
> `text = resp.content if isinstance(resp.content, str) else str(resp.content)`

### 2.2 流式与批量

```python
# 流式：逐块输出，适合打字机效果
for chunk in llm.stream("用三句话介绍 asyncio"):
    print(chunk.content, end="", flush=True)

# 批量：多条输入并行请求
results = llm.batch(["1+1=?", "2+2=?", "3+3=?"])
for r in results:
    print(r.content)
```

### 2.3 提示模板与 LCEL 管道

`ChatPromptTemplate` 把提示词做成带变量的模板；LCEL 用 `|` 把各个组件串成一条链：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，用一句话回答。"),
    ("human", "{question}"),
])

chain = prompt | llm | StrOutputParser()
print(chain.invoke({"role": "Python 老师", "question": "什么是上下文管理器？"}))
```

- `|` 的含义：前一个组件的输出作为后一个组件的输入，`invoke` 时只需传模板变量组成的 dict。
- `StrOutputParser` 把 `AIMessage` 剥成纯字符串；不写它的话 `chain.invoke(...)` 返回 `AIMessage`。
- 链同样支持 `.stream()` 和 `.batch()`。

### 2.4 结构化输出

让模型按固定格式返回（推荐 `with_structured_output`，底层用工具调用/JSON 模式）：

```python
from pydantic import BaseModel, Field

class Judgment(BaseModel):
    category: str = Field(description="technical 或 general")
    reason: str = Field(description="判断理由，一句话")

structured_llm = llm.with_structured_output(Judgment)
result = structured_llm.invoke("如何用 asyncio 实现一个下载器？")
print(result.category, result.reason)   # 直接得到 Judgment 对象，不用手动解析
```

比起你 `langchain_study.py` 里「让模型回一个词 + strip/lower + 子串判断」的土办法，结构化输出更可靠，后面可以把 `classify` 节点升级成这种写法。

不用 Pydantic 也可以：`llm.with_structured_output(dict)` 或 `JsonOutputParser`。

### 2.5 工具（Tool）

工具 = 给模型一个「可以调用的函数」。用 `@tool` 装饰，**docstring（或 description）是模型判断什么时候调用的依据**：

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"{city}: 晴，25°C"

# 把工具绑定到模型：模型返回的不再是文本，而是「调用请求」
llm_with_tools = llm.bind_tools([add, get_weather])

resp = llm_with_tools.invoke("帮我算一下 3 加 4")
print(resp.content)       # 可能为空
print(resp.tool_calls)    # [{'name': 'add', 'args': {'a': 3, 'b': 4}, 'id': 'call_xxx', 'type': 'tool_call'}]
```

关键点：模型**只会「请求」调用**，不会真的执行函数；执行工具、把结果塞回对话的是你自己（或 LangGraph 的 `ToolNode`，见 3.5）。

### 2.6 检索 RAG（简述）

RAG = 先把文档切块 → 向量化入库 → 问题来了先检索相关片段 → 拼进提示词让模型回答。

```bash
pip install langchain-text-splitters langchain-chroma
```

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

docs = [Document(page_content="……你的长文档内容……")]

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(
    model=os.getenv("EMBED_MODEL"),      # 需要嵌入模型（如 text-embedding-3-small）
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

found = retriever.invoke("你的问题")
context = "\n\n".join(d.page_content for d in found)

prompt = ChatPromptTemplate.from_messages([
    ("system", "根据以下资料回答问题：\n{context}"),
    ("human", "{question}"),
])
rag_chain = prompt | llm | StrOutputParser()
print(rag_chain.invoke({"context": context, "question": "你的问题"}))
```

> 备注：嵌入模型和聊天模型是两种不同的模型，`BASE_URL` 通常需要同样支持 `/embeddings` 接口；不支持的话换本地嵌入模型（如 HuggingFace / Ollama）。

---

## 3. LangGraph 核心

### 3.1 核心概念

| 概念 | 作用 |
|---|---|
| **State** | 全局共享的状态（通常 `TypedDict`），节点读它、返回增量改它 |
| **Node** | 一个普通函数 `def node(state) -> dict`，返回要更新的字段 |
| **Edge** | 固定跳转：A 执行完 → B |
| **Conditional Edge** | 按状态动态路由：根据 `state` 决定下一步去哪个节点 |
| **START / END** | 图的入口 / 出口常量 |
| **compile()** | 把定义好的 builder 编译成可执行图（编译后才能 `invoke` / `stream`） |

执行模型：`invoke` 从 `START` 开始，按边依次执行节点；**节点的返回值被「合并」进 state**（不是替换整个 state，没返回的 key 保持原值 → 所以节点只返回自己改动的字段）。

### 3.2 最小例子

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    x: int

def double(state: State) -> dict:
    return {"x": state["x"] * 2}

builder = StateGraph(State)
builder.add_node("double", double)
builder.add_edge(START, "double")
builder.add_edge("double", END)

graph = builder.compile()
print(graph.invoke({"x": 2}))     # {'x': 4}
print(graph.get_graph().draw_mermaid())   # 打印 mermaid 图源，可贴到 mermaid 编辑器看流程图
```

### 3.3 条件边（对应你的 `langchain_study.py`）

```python
from typing import TypedDict, Literal

class State(TypedDict):
    question: str
    category: str
    answer: str

def classify(state: State) -> dict:
    # 这里可以让模型分类（你的文件里是字符串判断，也可以用 2.4 的结构化输出）
    ...

def route(state: State) -> Literal["technical", "general"]:
    return "technical" if state["category"] == "technical" else "general"

builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("technical", handle_technical)   # 省略节点定义，同你的文件
builder.add_node("general", handle_general)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,                                          # 路由函数：返回字符串
    {"technical": "technical", "general": "general"},  # 返回值 → 目标节点 的映射
)
builder.add_edge("technical", END)
builder.add_edge("general", END)

graph = builder.compile()
result = graph.invoke({"question": "……", "category": "", "answer": ""})
print(result["answer"])
```

> 路由函数的返回值必须能被 `{返回值: 目标节点}` 映射（或者直接返回目标节点名，省略第三个参数）。路由函数只负责「指路」，不要在里面调模型。

### 3.4 状态 reducer 与多轮对话（checkpointer）

上面的 State 是「覆盖式更新」：节点返回什么，字段就变成什么。要让**消息列表自动追加**，用 reducer：

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    messages: Annotated[list, add_messages]     # add_messages = reducer：追加而不是覆盖

def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# 编译时传入 checkpointer：状态会被持久化，可按 thread_id 续接
graph = builder.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "user-1"}}   # 同一个 thread_id = 同一段对话

r = graph.invoke({"messages": [{"role": "user", "content": "你好，我叫小明"}]}, config)
print(r["messages"][-1].content)

r = graph.invoke({"messages": [{"role": "user", "content": "我叫什么名字？"}]}, config)
print(r["messages"][-1].content)    # 模型能回答出「小明」——历史被 checkpointer 记住了
```

要点：

- **没有 checkpointer，每次 invoke 都是全新状态**，多轮对话就无从谈起；`MemorySaver` 是内存版（重启即丢），生产环境换 `SqliteSaver` / Postgres 等。
- 每次 invoke 只传「新消息」，历史由 reducer + checkpointer 自动合并。
- LangGraph 还内置了等价的预置状态类：`from langgraph.graph import MessagesState`（就是 `messages: Annotated[list, add_messages]` 的 TypedDict）。
- 不同 `thread_id` 互相隔离，互不串话。

### 3.5 工具调用 Agent（ReAct 循环）

把「模型要调工具 → 执行工具 → 结果回给模型 → 模型给最终回答」这个循环画成图：

```python
from typing import Annotated, TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b

tools = [add, multiply]
llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def agent(state: State) -> dict:
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))          # ToolNode：执行最后一条 AIMessage 里的 tool_calls

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    tools_condition,        # 预置路由器：有 tool_calls → "tools"；否则 → END
)                           # 默认映射就是 {"tools": "tools", "__end__": END}
builder.add_edge("tools", "agent")                  # 工具执行完，回到模型继续

graph = builder.compile()

result = graph.invoke({"messages": [{"role": "user", "content": "3 加 4 再乘以 2 等于多少？"}]})
for m in result["messages"]:
    m.pretty_print()
```

执行轨迹：`agent`（请求调 add）→ `tools`（执行）→ `agent`（请求调 multiply）→ `tools` → `agent`（给出最终答案）→ END。

**预置版**：以上整个图可以直接用一行代替（简单场景推荐）：

```python
from langgraph.prebuilt import create_react_agent

agent_graph = create_react_agent(llm, tools)       # 也可加 checkpointer=MemorySaver()
result = agent_graph.invoke({"messages": [{"role": "user", "content": "3 加 4 再乘以 2 等于多少？"}]})
print(result["messages"][-1].content)
```

> 新版 LangGraph（1.x）里推荐 `from langchain.agents import create_agent`，`create_react_agent` 仍可用但已是过渡 API。

### 3.6 流式输出

```python
# updates：每执行完一个节点吐一次它的状态增量
for chunk in graph.stream(
    {"messages": [{"role": "user", "content": "介绍下装饰器"}]},
    config,
    stream_mode="updates",
):
    print(chunk)     # 如 {'agent': {'messages': [AIMessage(...)]}}

# messages：把模型逐 token 的输出吐出来（适合打字机效果）
for msg_chunk, metadata in graph.stream(
    {"messages": [{"role": "user", "content": "介绍下装饰器"}]},
    config,
    stream_mode="messages",
):
    print(msg_chunk.content, end="", flush=True)
```

### 3.7 人工介入（interrupt）

在节点里调用 `interrupt()` 让图暂停，等人类给答复后用 `Command(resume=...)` 恢复。**必须配置 checkpointer**（暂停时状态要存下来）：

```python
from langgraph.types import interrupt, Command

def review(state: State) -> dict:
    decision = interrupt({"message": "即将发送邮件，是否确认？"})   # 从这里暂停
    return {"messages": [AIMessage(content=f"人工决定：{decision}")]}

# ……把它接进图里并 compile(checkpointer=MemorySaver())……

# 第一次 invoke 会在 interrupt 处停下
result = graph.invoke({"messages": [{"role": "user", "content": "发邮件"}]}, config)

# 人看过之后恢复执行，resume 的值就是 interrupt() 的返回值
result = graph.invoke(Command(resume="yes"), config)
```

---

## 4. 综合实战：带工具和记忆的问答助手

把 3.4 和 3.5 合起来 —— 有工具调用能力、又记得多轮对话：

```python
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("MODEL"),
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b

tools = [add]
llm_with_tools = llm.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

SYSTEM = SystemMessage(content="你是一个乐于助人的助手。需要计算时请使用工具。")

def agent(state: State) -> dict:
    return {"messages": [llm_with_tools.invoke([SYSTEM] + state["messages"])]}

builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "demo-1"}}

r1 = graph.invoke({"messages": [{"role": "user", "content": "我叫阿伟，帮我算 12 加 30"}]}, config)
print(r1["messages"][-1].content)

r2 = graph.invoke({"messages": [{"role": "user", "content": "我刚才说我在算什么？"}]}, config)
print(r2["messages"][-1].content)   # 记得上文 + 以前的工具调用结果
```

---

## 5. 常见坑

1. **忘了 `load_dotenv()` 或 `.env` 变量名写错** → `api_key` 为 `None` 报 401。建议启动时 `assert os.getenv("API_KEY")`。
2. **工具函数的 docstring 必须写**，它是模型决定「调不调、调哪个」的唯一依据；参数要有类型注解。
3. **多轮对话没生效**：检查是否同时满足 ①State 用了 `add_messages` reducer ②编译时传了 `checkpointer` ③invoke 时带了固定的 `thread_id`。
4. **节点返回了 State 里不存在的 key** → `InvalidUpdateError`；反之节点可以不返回任何 key（返回 `{}`）。
5. **Agent 死循环**（模型反复调工具）：默认递归上限 25 步，会抛 `GraphRecursionError`；可以在 config 里调 `{"recursion_limit": 50, "configurable": {...}}`，但更好的是检查工具是否报错/返回了模型看不懂的东西。
6. **`response.content` 不一定是 str**：部分模型（多模态、部分中转站）返回 list，直接 `.strip()` 会炸；做判断前先 `isinstance(..., str)`。
7. **包名装错**：`ChatOpenAI` 在 `langchain-openai` 包里，只装 `langchain` 会 `ImportError`。
8. **`MemorySaver` 重启进程就没了**：跨进程持久化要换 `langgraph.checkpoint.sqlite.SqliteSaver`（`pip install langgraph-checkpoint-sqlite`）等。
9. **`.env` 千万不要提交**（你的 `.gitignore` 已处理）。

---

## 6. 学习路线与资料

建议按顺序：

1. 消息 + `invoke`/`stream`（2.1–2.2）→ 2. 提示模板 + LCEL（2.3）→ 3. 结构化输出（2.4）
2. 工具定义 + `bind_tools` 看 `tool_calls`（2.5）
3. StateGraph 最小例子（3.2）→ 条件边（3.3，就是你的 `langchain_study.py`）
4. `add_messages` + checkpointer 多轮对话（3.4）
5. `ToolNode` + `tools_condition` 搭 ReAct Agent（3.5），再用 `create_react_agent` 对比
6. 流式（3.6）→ interrupt 人工介入（3.7）
7. RAG（2.6）→ 把检索器包成工具，塞给 3.5 的 Agent（即 "RAG Agent"）

官方文档：

- LangChain（Python）：https://python.langchain.com/docs/introduction/
- LangGraph：https://langchain-ai.github.io/langgraph/
- LangGraph 示例仓库：https://github.com/langchain-ai/langgraph/tree/main/examples
- API 参考：https://python.langchain.com/api_reference/
