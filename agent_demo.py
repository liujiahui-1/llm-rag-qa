# -*- coding: utf-8 -*-
"""
agent_demo.py —— P1 第 6 项：Agent 基础（ReAct 循环，手写版）

前两课的合体：
  Function Calling 教了"模型会点单"（要工具）
  结构化输出教了"模型交规整的 JSON"
  Agent = 把两者拼起来：模型每轮交一个 JSON，里面写着【想法 + 决定】，
          程序照着执行，把结果喂回去，循环到模型说"干完了"为止。

这个循环叫 ReAct：想一步（Reason）→ 动一步（Act）→ 看结果（Observe）→ 再想……

跟 fc_demo 的区别：
  fc_demo 用的是 API 的"官方点单通道"（tool_calls 字段）
  这里是我们自己用 JSON 规定思考格式——面试可以说出两种实现，加分。

用法：
    D:\\python3147\\python.exe agent_demo.py

观察三件事：
  1. 简单问题，模型几轮就 finish？
  2. 对比类问题（要查两个主题），模型会不会自己分两步检索？
  3. thought 里模型写的小算盘长什么样
"""
import json
import os
import sys
import requests
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from step3_ask import retrieve

API_URL = "https://api.deepseek.com/chat/completions"

SYSTEM_PROMPT = (
    "你是一个会自己干活的智能体（Agent），负责回答学校学生事务问题。"
    "你有一个工具 search_knowledge，可以检索学校规定知识库。\n"
    "每一轮你必须输出一个合法的 json 对象，且只包含这四个字段：\n"
    '  thought: 字符串，你这一轮的想法（信息够不够？下一步查什么？）\n'
    '  action: 字符串，只能是 "search"（去检索）或 "finish"（交答案收工）\n'
    '  action_input: 字符串，action 为 search 时填要检索的问题；为 finish 时填空字符串 ""\n'
    '  final_answer: 字符串，action 为 finish 时填最终回答（150字内）；否则填 ""\n'
    "不要输出 json 以外的任何文字。"
)


def chat(messages):
    """发一轮对话，强制 JSON 返回（昨晚学的 response_format 直接复用）"""
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def run_agent(question):
    """跑一个完整的 ReAct 循环：想 → 查 → 喂回去 → 再想……直到 finish"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"任务：{question}"},
    ]

    for turn in range(1, 6):  # 最多 5 轮，防止模型无限循环
        raw = chat(messages)
        data = json.loads(raw)
        print(f"[第 {turn} 轮] 想法：{data['thought']}")

        if data["action"] == "finish":
            print(f"[第 {turn} 轮] 干完了！最终回答：{data['final_answer']}")
            return  # return：函数到这里结束（你已经在 return result 里见过它）

        # ===== TODO 1：真去检索，把结果拼成观察文本 =====
        hits, scores = retrieve(data["action_input"])
        observation = "\n".join(f"块{c['id']}：{c['text']}" for c in hits)

        # ===== TODO 2：把观察结果喂回给模型 =====
        messages.append({"role": "user","content": f"观察结果：\n{observation}\n\n请继续输出下一轮 json。"})


if __name__ == "__main__":
    questions = [
        "转专业需要满足什么条件？",                              # 一次检索就该够
        "对比转专业和成绩记载的规定，它们分别强调什么？",        # 得查两次，看模型会不会自己规划
    ]
    for q in questions:
        print("=" * 62)
        print(f"任务：{q}")
        run_agent(q)
        print()
