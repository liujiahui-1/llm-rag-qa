# -*- coding: utf-8 -*-
"""
langgraph_demo.py —— LangGraph 状态图版 RAG 问答

与 agent_demo.py（手写 ReAct 循环）的对照：
  agent_demo 用 for 循环手写 ReAct 循环；本文件把同样的流程
  交给 LangGraph 框架管理：开发者只声明节点（处理函数）与边（流转规则），
  框架负责调度。两种实现各做过一遍。

核心概念：
  State（状态）   = 全图共享的状态字典，所有节点可读、可通过返回值更新
  Node（节点）    = 处理函数：接收 state → 处理 → 返回要更新的字段
  Edge（边）      = 节点间的流转规则
  Graph（图）     = 节点 + 边构成的整体流程

本文件的流程图：

    START → retrieve（检索）→ [route 判断：材料是否为空] → answer（生成答案）→ END
                                                   └→ fallback（兜底拒答）→ END

用法：
    D:\\python3147\\python.exe langgraph_demo.py
"""
import os
import sys
import requests
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from step3_ask import retrieve
from langgraph.graph import StateGraph, START, END

API_URL = "https://api.deepseek.com/chat/completions"


# ---------- 状态定义 ----------

class State(TypedDict):
    """全图共享状态。TypedDict：本质是字典，但声明了合法的键与类型"""
    question: str    # 用户的原始问题
    material: str    # 检索节点拼好的材料
    answer: str      # 生成节点写出的答案


# ---------- 节点函数 ----------

def retrieve_node(state):
    """检索节点：读 question → 检索 → 拼材料。节点只返回要更新的字段，不返回整张卡"""
    question = state["question"]
    hits, scores = retrieve(question)
    material = "\n".join(f"块{hit['id']}：{hit['text']}" for hit in hits)
    return {"material": material}


def answer_node(state):
    """生成节点：材料 + 问题组装 messages → 调模型 → 返回答案"""
    messages = [
        {"role": "system", "content": f"你是学校事务问答助手，只根据材料回答，材料见下：{state['material']}"},
        {"role": "user", "content": state["question"]},
    ]
    answer = chat(messages)
    return {"answer": answer}


def fallback_node(state):
    """兜底节点：检索无结果时礼貌拒答"""
    print("[兜底] 材料为空，拒答")
    return {"answer": "抱歉，知识库里没有能回答这个问题的材料。"}


def route(state):
    """条件边：按 material 是否为空决定流向 answer 还是 fallback"""
    if state["material"].strip():
        return "answer"
    return "fallback"


# ---------- 模型调用 ----------

def chat(messages):
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0.2,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ---------- 构建并编译状态图 ----------

def build_graph():
    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        route,
        {"answer": "answer", "fallback": "fallback"},
    )
    graph.add_edge("answer", END)
    graph.add_edge("fallback", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    for question in [
        "转专业需要满足什么条件？",
        "学生证丢了怎么补办？",
    ]:
        print(f"\n{'=' * 50}\n问题：{question}")
        result = app.invoke({"question": question, "material": "", "answer": ""})
        print(f"材料用了：{result['material'][:60]}...")
        print(f"回答：{result['answer']}")
