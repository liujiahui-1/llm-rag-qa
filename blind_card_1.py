# -*- coding: utf-8 -*-
"""
blind_card_1.py —— 编码练习 #1：不借助参考代码，从零实现块统计函数

训练目标：脱离参考代码独立起笔，检验遍历 / len / f-string / 切片 / 字典构建的掌握度。

任务：实现 summarize_chunks(chunks)
  输入：chunks 为字典列表，每项形如 {"id": 块号, "page": 页码, "text": 原文}
  输出：字典，包含三个键：
        "total_chars"  → 所有块的 text 字符数总和
        "longest_id"   → 字数最多的块的 id（并列时取先出现的）
        "preview"      → 最长块预览，格式："块{id}：{text 前 20 字}……"

用法：
    D:\\python3147\\python.exe blind_card_1.py
"""


def summarize_chunks(chunks):
    total_chars = 0
    longest_id = 0
    longest_text = ""
    for chunk in chunks:
        if len(chunk["text"]) > len(longest_text):
            longest_id = chunk["id"]
            longest_text = chunk["text"]
        total_chars += len(chunk["text"])
    preview = f"块{longest_id}：{longest_text[:20]}……"
    return {"total_chars": total_chars, "longest_id": longest_id, "preview": preview}


# ========== 测试 ==========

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
    print("编码练习 #1：全部测试通过 ✓")
    print(f"结果：{r}")
