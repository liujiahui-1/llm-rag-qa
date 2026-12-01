# -*- coding: utf-8 -*-
"""
explain_app.py —— 把 app.py 拆开，一步一打印

app.py 只有 225 行，但真正的"新知识"只有 4 件事：
  1. HTTP 请求/响应到底长什么样（就是一段有固定格式的文本）
  2. 路由表：5 个接口 = 5 条"地址 -> 函数"的对照表
  3. 一次提问在服务里走了哪几步（全是搬运，没有新算法）
  4. SSE 流式：模型一个字一个字吐，我们一个字一个字转发

运行：
    D:\\python3147\\python.exe examples/explain_app.py

如果服务已经启动（uvicorn app:app --port 8000），脚本会真的发一次请求，
把真实的 HTTP 响应打印出来；没启动就跳过，不影响其他步骤。
"""
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def show(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


# ==================================================================
show("第 1 步：先看问题 —— 三个脚本现在只能这么用")
# ==================================================================
print("""现在的用法：
    终端里敲  python step3_ask.py
    程序问你：请输入问题
    你打字：奖学金多少钱
    屏幕上出答案
    然后程序结束，想再问一次要重新敲命令

三个硬伤：
    · 一次只能一个人用（你占着终端，别人进不来）
    · 别人想用必须装 Python + 装 7 个包 + 有你的 .env 密钥
    · 手机、小程序、网页全都调不了它

服务化 = 把这套东西挂在一个"常驻的窗口"后面，
        谁按约定的格式敲窗，它就干活，干完把结果递出来。
        这个"窗口 + 敲窗约定"就叫 HTTP 接口。""")


# ==================================================================
show("第 2 步：HTTP 请求就是一段纯文本（看清楚它长什么样）")
# ==================================================================
print("""你在浏览器敲 http://127.0.0.1:8000/api/ask 时，
浏览器实际发出去的是一段**纯文本**（真的就是字，没有任何魔法）：

    POST /api/ask HTTP/1.1          <- 第一行：方法 + 路径 + 协议版本
    Host: 127.0.0.1:8000            <- 下面几行叫"请求头"
    Content-Type: application/json
    Content-Length: 38
                                    <- 空一行，表示头结束了
    {"question": "奖学金多少钱"}     <- 空行之后是"请求体"，真正的数据

服务器回的也是一段纯文本：

    HTTP/1.1 200 OK                 <- 状态码：200 成功 / 400 你参数错了 / 500 我崩了
    Content-Type: application/json
                                    <- 空一行
    {"answer": "国家奖学金八千元", "sources": [...]}   <- 响应体

所以「接口」这个词一点都不玄：
    方法(POST/GET) + 路径(/api/ask) + 请求体的形状  =  一个接口的定义

FastAPI 干的活就是：读这段文本 -> 找到对应函数 -> 传参 -> 把返回值拼回这段文本。""")


# ==================================================================
show("第 3 步：路由表 —— 5 个接口就是 5 行「地址 -> 函数」的对照")
# ==================================================================
print("app.py 里写了 5 个 @app.get / @app.post 装饰器。")
print("装饰器做的事：把下面那个函数登记到 FastAPI 的内存表里。\n")

from app import app   # 只 import，不启动服务器（__main__ 保护）

print(f"{'方法':<6}{'路径':<20}{'对应函数':<20}作用")
print("-" * 78)
purpose = {
    "/": "返回前端页面 HTML",
    "/api/health": "健康检查：库里多少块、来自哪个 PDF",
    "/api/ask": "提问，一次性返回完整答案",
    "/api/ask/stream": "提问，边生成边返回（前端用这个）",
    "/api/upload": "上传 PDF，重建知识库",
}
for route in app.routes:
    path = getattr(route, "path", None)
    if not path:
        continue
    methods = ",".join(sorted(getattr(route, "methods", []) or []))
    name = getattr(route, "name", "")
    note = purpose.get(path, "（FastAPI 自带的 /docs、/openapi.json 等）")
    print(f"{methods:<6}{path:<20}{name:<20}{note}")

print("""
这就是「接口清单」——项目对外暴露的全部入口。
注意 FastAPI 自带了 /docs：浏览器打开 http://127.0.0.1:8000/docs
它会根据上面这张表自动生成一个可以点着测的页面 —— 这是 FastAPI 相对 Flask 最大的加分项。""")


# ==================================================================
show("第 4 步：一次提问，服务里走了 5 步（没有一步是新算法）")
# ==================================================================
print("""看 app.py 的 ask() 函数（第 94-124 行），按顺序：

    ① retrieve(问题, top_k)                     <- 调 step2 的余弦检索
       返回 hits（命中的块）和 scores（相似度）

    ② build_prompt(问题, zip(hits, scores))      <- 调 step3 的拼 Prompt
       拼出："规则 + 材料(带页码) + 问题"

    ③ requests.post(DEEPSEEK_URL, ...)          <- 调 step3 里同一个 API
       把拼好的 Prompt 发给 DeepSeek

    ④ resp.json()["choices"][0]["message"]["content"]
       从返回的 JSON 里挖出答案字符串（四层返回结构）

    ⑤ return {"answer": ..., "sources": [...]}  <- 打包成 JSON 还给前端

注意：服务层一行业务逻辑都没有，它只是"接线员"。
这是软件工程里最重要的一条原则 —— 叫「关注点分离」：
    业务逻辑（怎么切、怎么算相似度、怎么拼）放在 step1/2/3
    传输逻辑（怎么收请求、怎么回结果）放在 app.py

服务化的实现思路：
    "我没有重写业务代码。原有三个脚本已经函数化，
     app.py 只做 import 和接口适配，所以命令行和 HTTP 两条入口共用同一套实现。"
这是「关注点分离」的直接体现：业务实现与传输入口解耦。""")


# ==================================================================
show("第 5 步：真发一次请求（服务在跑才看得到）")
# ==================================================================
import requests

BASE = "http://127.0.0.1:8000"


def live():
    try:
        r = requests.get(f"{BASE}/api/health", timeout=2)
        return r.json()
    except Exception:
        return None


state = live()
if not state:
    print("（服务没启动，跳过。想看真实效果先开一个终端跑：")
    print("     D:\\python3147\\python.exe -m uvicorn app:app --port 8000 ）")
else:
    print("① 健康检查 GET /api/health")
    print("   返回：", json.dumps(state, ensure_ascii=False))
    print(f"   翻译：现在库里有 {state.get('chunks')} 块，来自 "
          f"{state.get('source')}，平均块长 {state.get('avg_len')} 字\n")

    print("② 提问 POST /api/ask  （真的会调模型，等几秒）")
    t0 = time.time()
    try:
        r = requests.post(f"{BASE}/api/ask",
                          json={"question": "国家奖学金多少钱", "top_k": 3},
                          timeout=90)
        data = r.json()
        print(f"   用了 {time.time() - t0:.1f} 秒")
        print("   答案：", data["answer"][:200].replace("\n", " "))
        print("   来源：")
        for s in data["sources"]:
            print(f"     第{s['page']}页 块{s['chunk_id']} 相似度{s['score']}  "
                  f"{s['preview'][:40]}...")
    except Exception as e:
        print("   调用失败：", e)

print("""
注意 ② 里那几个 sources：api 不只回答案，还回"答案来自哪一块、相似度多少"。
这就是 RAG 相对纯大模型的核心价值 —— 可溯源。
防模型"胡说"的关键就在这里：出处一起返回，用户能自己核。""")


# ==================================================================
show("第 6 步：SSE 流式 —— 所谓「流」的到底是什么")
# ==================================================================
print("""普通请求（/api/ask）：
    前端发问 -> 服务器憋 5 秒 -> 一次性蹦出整段答案
    用户盯着空屏幕 5 秒，会以为卡死了

流式（/api/ask/stream）：
    前端发问 -> 服务器每生成一个字就立刻往外推一个字
    用户看到文字一个个蹦出来，感觉"它在想"

技术上，服务器往外推的每一小块，格式长这样（SSE = Server-Sent Events）：

    data: {"delta": "国家"}\\n\\n
    data: {"delta": "奖学金"}\\n\\n
    data: {"delta": "为八千元"}\\n\\n
    data: [DONE]\\n\\n

规则只有三条：
    · 每行以 data: 开头
    · 行尾必须是两个换行 \\n\\n（这是"一条消息到此结束"的分隔符，少一个浏览器就不认）
    · 最后发一条 data: [DONE] 告诉前端"没了"

app.py 里 sse() 函数就是在拼这个格式，stream_model() 在解析 DeepSeek 回来的流。
下面手动模拟一遍这个格式：""")

for piece in ["国家", "奖学金", "为八千元", "，", "按学年发放"]:
    print(f"    data: {json.dumps({'delta': piece}, ensure_ascii=False)}")
    print()                      # 这个真实空行 = 那个 \n\n，代表一条消息结束
    time.sleep(0.15)
print("    data: [DONE]")
print()

print("""
左边这一列就是浏览器网络面板里真实看到的东西。
所以"流式输出"这个词一点都不神秘：就是服务器不憋着，生成一点发一点，
前端收到一点就往外 append 一点。

⚠️ 延伸知识：SSE 和 WebSocket 的区别（两种流式方案）：
    SSE 是单向（服务器 -> 浏览器），基于普通 HTTP，实现简单，适合"只推文字"
    WebSocket 是双向，要专门协议，适合聊天室那种双方都要说话的场景
    我这个场景只需要服务器往外推字，所以 SSE 足够，没必要上 WebSocket。
""")


# ==================================================================
show("第 7 步：upload 接口做了三件事（落盘 / 切分 / 重建）")
# ==================================================================
print("""看 app.py 的 upload()（第 191-218 行）：

    ① 落盘：把上传的 PDF 存到 data/ 目录
       shutil.copyfileobj(file.file, f)   <- 分块写，避免大文件一次吃满内存

    ② 切分：split_pdf(dest)              <- 调 step1 的切分
       300 字一块、50 字重叠、按句号断句

    ③ 重建：build_vectors()              <- 调 step2，重建 15×1024 的矩阵

三步跑完才返回，所以传大文件会等几秒。
已知局限（同步阻塞）：
    "整条链路是同步的，文件大时请求会阻塞。真实产品应该扔到后台任务队列
     （Celery / Redis Queue），接口立刻返回'已接收'，前端轮询进度。
     我目前是单机 demo，没做这一层。" """)


# ==================================================================
show("第 8 步：三句话总结")
# ==================================================================
print("""
① 为什么服务化：
   "原来三个脚本只能在命令行单机跑，封成 HTTP 服务后，浏览器、手机、
    任何语言都能调，而且不再是'一次一个人'。"

② 怎么服务化（最重要，体现工程能力）：
   "业务代码一行没改。step1/2/3 早就函数化了，app.py 只做 import 和
    接口适配，命令行和 HTTP 两条入口共用同一套实现。"

③ 流式怎么做的：
   "后端把模型的 SSE 流逐块解析后转发成 SSE 格式（data: {...}\\n\\n），
    前端用 fetch + ReadableStream 边收边渲染。用 SSE 而不用 WebSocket，
    是因为这个场景只需要服务器单向推字。"


========== 复习自检 ==========

Q1. 五个接口分别是哪五个？各自干什么？
    （提示：一个页面、一个体检、两个提问、一个上传）

Q2. 为什么 app.py 里没有重新写"怎么切分""怎么算相似度"？
    这样写有什么好处？

Q3. 流式输出里，服务器每推一小块，那一小块的文本格式是什么？
    为什么结尾要两个换行？

""")
