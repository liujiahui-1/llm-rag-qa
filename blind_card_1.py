# -*- coding: utf-8 -*-
"""
blind_card_1.py —— 盲写卡 #1（新训练协议：20 分钟，不看任何旧代码，从零写）

规则（先读再动手）：
  1. 不许翻看 structured_output_demo.py / agent_demo.py / 手册
  2. 卡住了先在纸上用中文写"这一步我想干嘛"，再翻译成代码
  3. 20 分钟写不完就停，把写到哪里了发我——半成品也是有效训练
  4. 写完自己跑测试，全过 = 自己判合格

任务：写一个函数 summarize_chunks(chunks)
  输入：chunks 是一个列表，里面每个元素是字典，有三个键：
        {"id": 块号, "page": 页码, "text": 原文}
  输出：一个字典，包含三个键：
        "total_chars"  → 所有块的 text 字数总和
        "longest_id"   → 字数最多的那块的 id（并列时取先出现的）
        "preview"      → 最长块的预览，格式："块{id}：{text 的前 20 字}……"

中文三步提示（每步一行，照着翻译就行）：
  第 1 步：遍历 chunks，累加每个 text 的长度，同时记录"目前最长"的是哪块
  第 2 步：用 f-string 拼 preview（取 text 前 20 个字符用切片 [:20]）
  第 3 步：把三个结果装进一个字典，return 出去

跑法：
    D:\\python3147\\python.exe blind_card_1.py
"""


# ========== 在下面从零写你的函数（这是你唯一能写的地方）==========


def summarize_chunks(chunks):
    total_chars = 0
    longest_id = 0
    longest_text = ""
    for chunk in chunks:
        if len(chunk["text"]) > len(longest_text) :
            longest_id = chunk["id"]
            longest_text = chunk["text"]
        total_chars += len(chunk["text"])
    preview = f"块{longest_id}：{longest_text[:20]}……"
    return {"total_chars": total_chars,"longest_id": longest_id, "preview": preview}


# ========== 以下是测试，写完直接跑，不许改 ==========

if __name__ == "__main__":
    chunks = [
        {"id": 1, "page": 3, "text": "转专业需要满足以下条件方可申请，学生须在每学期开学两周内提交申请表。"},
        {"id": 2, "page": 5, "text": "成绩记载办法：课程成绩由平时成绩和期末成绩按比例构成。"},
        {"id": 3, "page": 7, "text": "奖学金评定每学年一次，按综合测评排名确定名单并公示。"},
    ]
    r = summarize_chunks(chunks)
    assert isinstance(r, dict), "返回值必须是字典"
    assert r["total_chars"] == 87, f"total_chars 不对，现在是 {r['total_chars']}"
    assert r["longest_id"] == 1, f"longest_id 不对，现在是 {r['longest_id']}"
    assert r["preview"].startswith("块1："), f"preview 格式不对：{r['preview']}"
    assert r["preview"].endswith("……"), "preview 结尾要有省略号"
    print("盲写卡 #1：全部测试通过 ✓")
    print(f"你的结果：{r}")
