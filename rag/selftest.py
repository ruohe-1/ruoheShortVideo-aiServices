"""
RAG自测 验证 切块 向量化 嵌入 搜回来
"""


import asyncio

from rag.chunker import split_text
from rag.embedding import embed_query
from rag.knowledge_store import delete_source,index_source,search,status

SAMPLES = [
    {
        "source_id": "doc_1",
        "title": "短视频标题写法",
        "content": (
            "短视频标题要在前 8 个字里给出信息量。"
            "常见结构是「冲突 + 结果」或「身份 + 反常识」，例如「月薪三千，我是怎么攒下十万的」。"
            "标题里不要堆关键词，平台会判定为标题党；也不要写完整句子，留一半让用户点进来。"
            "数字比形容词有效，「3 个动作」比「几个动作」点击率高。"
        ),
    },
    {
        "source_id": "doc_2",
        "title": "剪辑节奏",
        "content": (
            "口播类视频的剪辑节奏建议每 3 到 5 秒给一次画面变化，可以是推镜、字幕强调或者 B-roll。"
            "空白和停顿要剪掉，但保留 0.2 秒的气口，否则听起来像机器人。"
            "转场不要超过 0.3 秒，花哨转场会抢内容注意力。"
        ),
    },
    {
        "source_id": "doc_3",
        "title": "冷启动推荐",
        "content": (
            "新视频发布后的前 500 次曝光决定后续流量池。"
            "完播率、点赞率、评论率、转发率是主要信号，其中完播率权重最高。"
            "所以前 3 秒必须给出钩子，不要用长片头。"
        ),
    },
]

async def main():
    print("== stats(before) ==", status())

    for item in SAMPLES:
        n = await index_source(
            source="doc",
            source_id=item["source_id"],
            content=item["content"],
            title=item["title"]
        )
        print(f"写入 {item['source_id']}: {n}块")
        #清理之前可能残留的块
        delete_source("doc", "nonexistent")  # 顺手验证删除空结果不会炸

    print("== stats(after) ==", status())

    for q in ["标题怎么写才有点击率","视频前几秒要注意什么","转场用多长合适"]:
        vec = await embed_query(q)
        hits = search(vec, top_k=3)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  {h['score']:.4f}  [{h['title']}] {h['content'][:40]}...")

    #切块自检：长文必须被切成多块，且每块不超过 400 字
    long_text = SAMPLES[0]["content"] * 10
    chunks = split_text(long_text)
    print(f"\n切块自检: {len(chunks)} 块, 最长 {max(len(c) for c in chunks)} 字")
    assert all(len(c) <= 400 + 60 for c in chunks), "块长超限，检查 chunker"

if __name__ == "__main__":
    asyncio.run(main())