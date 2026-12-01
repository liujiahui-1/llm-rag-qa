# -*- coding: utf-8 -*-
"""
langgraph_demo.py —— P1 第 7 项：LangGraph（满帮 JD 点名的那门框架）

一句话定位：
  昨晚的 agent_demo 是"手搓发动机"——ReAct 循环用 for 循环手写的。
  LangGraph 是"官方发动机工厂"——同样的循环，人家封装好了，
  你只需要告诉它：有哪些工位（节点）、传送带怎么走（边）。

四个新概念（对着下面的图看）：
  State（状态）   = 一张公共登记卡，所有工位都能读、能写
  Node（节点）    = 一个工位，就是一个函数：收登记卡 → 干活 → 把更新的字段交回去
  Edge（边）      = 传送带：干完这个工位，卡送到哪个工位
  图（Graph）     = 工位 + 传送带拼出来的整条流水线

本文件的流水线长这样：

    START → retrieve（检索）→ [判断：材料够不够] → answer（生成答案）→ END
                                              └→ fallback（兜底拒答）→ END

分工（按新训练协议）：
  TODO 1 / TODO 2 = 节点函数 → 你盲写（全是你写过的旧积木，中文提示在 TODO 注释里）
  末尾的"搭流水线"= 官方 API 样板 → 今天只看不写，先混个脸熟

用法：
    D:\\python3147\\python.exe langgraph_demo.py
"""
import json
import os
import sys
import requests
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv

from examples.explain_prompt import material

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from step3_ask import retrieve
from langgraph.graph import StateGraph, START, END

API_URL = "https://api.deepseek.com/chat/completions"


# ---------- 第 1 部分：State（公共登记卡，已写好）----------

class State(TypedDict):
    """整条流水线共享的状态卡。TypedDict 的意思：这是个字典，但规定了有哪些键"""
    question: str    # 用户的原始问题
    material: str    # 检索工位拼好的材料
    answer: str      # 生成工位写出的答案


# ---------- 第 2 部分：你写的两个节点函数 ----------

def retrieve_node(state):
    """检索工位：从登记卡上拿 question，去检索，把材料写回登记卡

    TODO 1：
      第 1 步：从 state 里取出 "question" 那一格，拿去 retrieve
      第 2 步：把检索结果拼成材料（每块一行，格式：块X：原文）
      第 3 步：return {"material": 拼好的材料}
      注意：节点函数的 return 只交"你更新了哪些格"，不用交整张卡
    """
    question = state["question"]
    hits,scores = retrieve(question)
    material = "\n".join(f"块{hit["id"]}：{hit["text"]}" for hit in hits)
    return {"material": material}

def answer_node(state):
    """生成工位：拿着材料 + 问题去问模型，把答案写回登记卡

    TODO 2（中文三步）：
      第 1 步：用 state 里的 "question" 和 "material" 拼一个 system 提示
              （内容大意：你是学校事务问答助手，只根据材料回答，格式见下）
      第 2 步：调 chat(messages) 拿回答（chat 在下面已写好，怎么调看它的参数）
      第 3 步：return {"answer": 模型的回答}
    """
    messages = [
        {"role" : "system", "content" : f"你是学校事务问答助手，只根据材料回答，材料见下{state["material"]}"},
        {"role" : "user", "content" : state["question"]}
    ]
    answer = chat(messages)
    return {"answer": answer}



# ---------- 第 3 部分：兜底节点 + 分流判断（已写好，看懂即可）----------

def fallback_node(state):
    """兜底工位：检索没捞到东西时，礼貌拒答"""
    print("[兜底] 材料为空，拒答")
    return {"answer": "抱歉，知识库里没有能回答这个问题的材料。"}


def route(state):
    """分流员：看登记卡上 material 有没有货，决定送去哪个工位"""
    if state["material"].strip():
        return "answer"
    return "fallback"


# ---------- 第 4 部分：聊天助手（已写好，照 agent_demo 的样子）----------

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


# ---------- 第 5 部分：搭流水线（官方 API 样板，今天只看不写）----------

def build_graph():
    graph = StateGraph(State)                      # 造一条流水线，规定登记卡样式
    graph.add_node("retrieve", retrieve_node)      # 安装工位：名字 → 函数
    graph.add_node("answer", answer_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "retrieve")              # 传送带：起点 → 检索
    graph.add_conditional_edges(                   # 分流传送带：检索完之后看 route 怎么说
        "retrieve",
        route,
        {"answer": "answer", "fallback": "fallback"},
    )
    graph.add_edge("answer", END)                  # 两个工位干完都送到终点
    graph.add_edge("fallback", END)

    return graph.compile()                         # 流水线点火，变成可运行的 app


# ---------- 跑起来 ----------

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
