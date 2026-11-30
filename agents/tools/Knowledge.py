"""RAG 检索工具：将平台知识库暴露给agent
这个工具不需要绑定userId
知识库是平台级的(已审核视频+运营文档) 不区分是谁在问
所以不用闭包(工厂)函数 直接模块级@tool即可
"""
import os
from dotenv import load_dotenv
from langchain_core.tools import tool

#from rag.embedding import embed_query
#from rag.knowledge_store import search
from rag.retrieval import search as retrieve

load_dotenv()

TOP_K = int(os.getenv("RAG_TOP_K","5")) # 先多取一点，去重后再截断
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE","0.25"))
MAX_CHUNK_CHARS = 300 # 单块最多喂给模型多少字

def _dedupe_by_source(hits: list[dict]) -> list[dict]:
    """
    同一个视频可能命中多个块,只保留分数最高的那一块
    目的是防止一个长视频的多个块把上下文塞满
    其他视频一条进不来 模型以为平台只有这一个视频
    保证多样性不丧失跟上下文不浪费
    :param hits: 第一次检索结果
    :return: 去重后的结果
    """
    best: dict[tuple,dict] = {}
    for h in hits:
        key = (h.get("source"),h.get("source_id"))
        # key不在或者存在但分数更高 替换原来的
        if key not in best or h.get("score",0) > best[key].get("score",0):
            best[key] = h
    # 按分数排序
    return sorted(best.values(),key=lambda x: x.get("score", 0), reverse=True)

@tool
async def search_knowledge(keyword: str, limit: int = 4) -> str:
    """
    检索平台知识库：已审核视频的标题、描述、标签、AI提取的内容、以及平台运营文档
    本工具只返回文字，不返回播放链接。
    什么时候调用：
    1.用户问「这类内容大概是什么样 / 讲了什么 / 有哪些可参考的素材 / 找灵感」等等
    2. 用户问某个具体视频讲了什么、是谁发的
    3. 你要举例说明时，例子必须来自平台，不能自己编
    什么时候不用调用：
    1. 纯方法论问题 怎么写标题、怎么剪辑等等 且不涉及平台上的具体内容时
    2. 平台功能怎么用(上传、审核、关注、私信)
    3. 用户要「找几个视频 / 推荐视频 / 能点开看的 / 给个链接」→ 应该用 search_videos
    :param keyword: 检索关键词 用用户问题里的主题词 不要整句照抄
    :param limit: 返回几个不同的视频/文档 默认4个最多6个
    :return: 检索结果
    """
    query = (keyword or "").strip()
    if not query:
        return "检索关键词为空,请换一个主题词再试."
    size = max(1, min(int(limit or 4), 6))

    try:
        # embedding是异步的 向量检索是同步的
        # 这里同步调用没问题 单线程事件循环里它一口气跑完，不会被别的任务插进来

        # vec = await embed_query(query)
        # hits = search(vec,top_k=TOP_K,min_score=MIN_SCORE)
        # 向量召回 → (BM25) → RRF → rerank 全在 retrieval 里，这里只管拿结果
        # 多要一些：下面还要按来源去重，只取 size 条可能去重后不够
        hits = await retrieve(query,top_k=min(size*2,10))
    except Exception as e:
        # 和 search_videos 一样：工具失败绝不能把整条流打断
        print(f"[assistant] 知识库检索失败: {e}")
        return (
            "平台知识库暂时不可用。请用你已有的通用经验回答，"
            "并明确告诉用户这次没能检索平台内容，不要编造平台上的视频。"
        )
    # 去重
    hits = _dedupe_by_source(hits)
    if not hits:
        return  f"平台知识库里没有和「{query}」相关的内容。请直接说明没找到，不要编造。"

    lines = [f"平台知识库检索到 {len(hits)} 条和「{query}」相关的内容（按相关度排序）："]
    for i,h in enumerate(hits,1):
        content = (h.get("content") or "").replace("\n"," ").strip()
        if len(content) > MAX_CHUNK_CHARS:
            content = content[:MAX_CHUNK_CHARS] + "..."

        meta = f"相关度 {h.get('score', 0):.2f}"
        if h.get("source") == "video":
            meta += f", 视频ID {h.get('video_id')}"

        lines.append(f"{i}. 《{h.get('title') or '未命名'}》（{meta}）\n   {content}")
    lines.append("引用以上内容时用《标题》标注来源；没出现在上面的视频一律不要提。")
    return "\n".join(lines)

