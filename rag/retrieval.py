"""RAG检索引擎：向量召回 + BM25召回  RRF融合 rerank 阈值
一次检索的完整链路：
  1) 向量召回 RAG_RECALL_K 条    —— 管"意思相近"
  2) BM25  召回 RAG_RECALL_K 条  —— 管"词面命中"（人名、专有名词、型号，向量经常漏）
  3) RRF 融合前两路              —— 只比名次，不比分数
  4) rerank 重排融合后的候选      —— 让"真正回答问题的那一段"浮到最前
  5) 阈值过滤 + 截断 top_k        —— 宁可不答，也别拿不相关内容喂模型

为什么不把 cosine 和 BM25 加权求和：
两者量纲完全不同（cosine 0~1，BM25 可以到 20+），权重得跟着语料调，
换一批数据就失效。RRF 只用名次：两路各自的"第 1 名"是等价的，
k=60 是原论文默认值，基本不用调。
"""
import os
from dotenv import load_dotenv
from networkx import exception

from rag import knowledge_store as ks
from rag.embedding import embed_query
from rag.rerank import RerankUnavailable,rerank

load_dotenv()

RECALL_K = int(os.getenv("RAG_RECALL_K","20")) # 每路召回的条数
FINAL_K = int(os.getenv("RAG_FINAL_K", "4"))      # 最终给模型的条数
RRF_K = int(os.getenv("RAG_RRF_K", "60"))      #RRF公式里的平滑常数
HYBRID = os.getenv("RAG_HYBRID","0") == "1" ## 混合检索开关
RERANK = os.getenv("RAG_RERANK", "1") == "1" #重排开关

#两个阈值管的事两种分数
# - 向量分是绝对量纲（跟语料强相关），已经有评测校准过，作为兜底闸门；永远是"向量分"（绝对量纲），用它过闸、用它展示
# - rerank 分是相对量纲（只在这批候选里有意义），只能当救援通道：只有它明显高时，才允许 cosine 低的块进来
VEC_MIN = float(os.getenv("RAG_MIN_SCORE","0.40"))
# RERANK_MIN = float(os.getenv("RAG_RERANK_MIN_SCORE","0.25"))
# rerank 分是相对量纲，只能当救援通道：只有它明显高时，才允许 cosine 低的块进来
RERANK_RESCUE_MIN = float(os.getenv("RAG_RERANK_RESCUE_MIN", "0.15"))

def _rrf_fuse(rankings: list[list[dict]],k: int = RRF_K) -> list[dict]:
    """
    RRF融合 score(d) = Σ 1/(k + rank_i(d))，rank 从 1 开始。
    只取名次的好处：不用管这一路的分数是 0.9 还是 42.7，
    两路各自的"第 1 名"在融合时等价。
    :param rankings: 每一路召回结果集
    :param k: RRF公式里的平滑常数
    :return:  融合结果 文档降序列表
    """
    fused: dict[str,dict] = {}
    for ranking in rankings: # 遍历每一路召回（比如向量一路，BM25一路）
        for rank,hit in enumerate(ranking,1): #遍历该路里的每一个结果，rank从1开始
            pid = hit["id"]
            if pid not in fused:
                entry = dict(hit) # 浅拷贝
                #如果是BM25召回的，没有vector字段，就设为0.0;向量通道就保留原始分
                entry.setdefault("vec_score",float(hit.get("score") or 0.0))
                entry["rrf"] = 0.0
                fused[pid] = entry

            # RRF公式 1 / (k + rank)
            fused[pid]["rrf"] += 1.0 / (k + rank)
    return sorted(fused.values(),key=lambda h:h["rrf"],reverse=True) # 文档降序列表

async def search(query: str,top_k:int = FINAL_K,min_score: float | None = None) -> list[dict]:
    """
    Agent 工具和 /internal/knowledge/search 共用的唯一检索入口。
    :param query:  用户问题（自然语言，不用自己分词）
    :param top_k: 最终返回几条
    :param min_score: 显式指定阈值（评测脚本扫阈值时用）；None = 走 .env
    :return:
    """
    query = (query or "").strip()
    if not query:
        return []
    # 1. 向量召回(海选 阈值后面卡)
    vec = await embed_query(query)
    vec_hits = ks.search(vec,top_k=RECALL_K,min_score=0.0) # 字典列表
    for h in vec_hits:
        h["vec_score"] = h["score"] # 暂存原始向量分
    rankings = [vec_hits]
    # 2. BM25召回 整条通道挂了也不能影响主流程（没装 jieba 时就会挂在这里）
    if HYBRID: # 混合检索开关
        try:
            from rag import bm25
            rankings.append(bm25.search(query,top_k=RECALL_K))
        except Exception as e:
            print(f"[rag] BM25 召回失败，本次降级为纯向量: {e}")

    # 3. RRF融合 如果只有一路（没开 BM25），直接用 vec_hits；如果两路都有，调用融合函数
    fused = _rrf_fuse(rankings) if len(rankings) > 1 else vec_hits
    # 4. rerank 重排融合后的候选 同样可失败：失败就保持原顺序，改用向量分过闸
    reranked = False
    # if RERANK and fused:
    #     try:
    #         # 提取文本内容或标题 送给重排模型
    #         order = await rerank(query,[h.get("content") or h.get("title") or ""  for h in fused])
    #         scores = dict(order)
    #         scored = []
    #         for i,h in enumerate(fused): # 如果重排模型有 top_n 限制，没返回的说明被截断了
    #             if i not in scores:
    #                 continue
    #             h["rerank_score"] = round(scores.get(i, 0.0), 4)
    #             h["score"] = h["rerank_score"] # 最终统一用 score 表示
    #             scored.append(h)
    #         if scored:
    #             fused = sorted(scored,key=lambda h:h["score"],reverse=True)
    #             reranked = True
    #     except RerankUnavailable as e:
    #         print(f"[rag] rerank 不可用，退回融合排序: {e}")
    # # 5. 无 Rerank 的降级处理与过闸（阈值过滤）
    # if not reranked:
    #     #没有rerank时候 score只能是向量分
    #     fused = sorted(fused,key=lambda h:h["vec_score"],reverse=True)
    #     for h in fused:
    #         h["score"] = h["vec_score"]
    #
    # # 过闸 如果没有执行重排（比如关了，或者重排失败了），按最初的 vec_score 排序，并把 score 还原为 vec_score
    # # RRF 分是"名次分"（0.0x 量级），拿它跟 0.40 比是没有意义的
    # th = min_score if min_score is not None else (RERANK_MIN if reranked else VEC_MIN)
    # return [h for h in fused if h["score"] >= th][:top_k]
    if RERANK and fused:
        try:
            order = await rerank(query, [h.get("content") or h.get("title") or "" for h in fused])
            scores = dict(order)
            for i,h in enumerate(fused):
                h["rerank_score"] = round(scores.get(i, 0.0), 4)
            fused.sort(key=lambda h:h["rerank_score"],reverse=True)
            reranked = True
        except RerankUnavailable as e:
            print(f"[rag] rerank 不可用，退回融合排序: {e}")
    # score 统一回"向量分"：
    # ① .env 的 RAG_MIN_SCORE 语义不变，历史评测继续有效；
    # ② 工具气泡上显示的"相关度"还是大家熟悉的余弦；
    # ③ BM25 独有的命中没有向量分，记 0，靠救援通道进。
    for h in fused:
        h.setdefault("vec_score",float(h.get("score") or 0.0))
        h["score"] = h["vec_score"]

    if not reranked:
        fused.sort(key=lambda h: h["score"], reverse=True)

    # 4) 过闸。min_score 是评测脚本扫阈值用的显式覆盖
    if min_score is not None:
        return [h for h in fused if h["score"] >= min_score][:top_k]
    #返回多个字典 由列表包着
    return [ h for h in fused if h["score"] >= VEC_MIN or h.get("rerank_score",0.0) >= RERANK_RESCUE_MIN][:top_k]
