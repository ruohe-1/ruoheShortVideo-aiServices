"""
DashScope gte-rerank重排模型
为什么单独一个文件：rerank 是一次外部 HTTP 调用，会超时、会限流、会欠费。
所以它必须**可失败**——失败就退回融合排序，绝不能让整条对话挂掉。
"""
import os
import httpx
from dotenv import load_dotenv
load_dotenv()

_API_KEY = os.getenv("DASHSCOPE_API_KEY","")
_RERANK_URL = os.getenv("DASHSCOPE_RERANK_URL","")
_MODEL = os.getenv("RAG_RERANK_MODEL", "gte-rerank-v2")
_TIMEOUT = float(os.getenv("RAG_RERANK_TIMEOUT", "8"))
# gte-rerank-v2 单次上限 500 条，但越多条越慢：20 条实测 0.5 秒，30 条是性价比上限
_MAX_DOCS = int(os.getenv("RAG_RERANK_MAX_DOCS", "30"))
# rerank 只判断"相不相关"，不需要全文；截断能省一半 token
_MAX_DOC_CHARS = int(os.getenv("RAG_RERANK_DOC_CHARS", "1500"))

class RerankUnavailable(Exception):
    """rerank 不可用（超时/限流/欠费/模型下线），调用方应退回原排序。"""

async def rerank(query: str,documents: list[str],top_n: int | None = None) -> list[tuple[int, float]]:
    """
    返回[(原下标,相关性分数)] 按分数降序
    这里抛异常而不是返回空列表：空列表和一条都不相关没办法区分
    调用方会误判成「没检索到」，把本来可用的结果也扔掉。
    :param query: 查询
    :param document: 要重排的文档列表
    :param top_n: 返回的条数限制
    :return: [(原下标,相关性分数)] 按分数降序
    """
    if not documents:
        return []
    if not _API_KEY:
        raise RerankUnavailable("DASHSCOPE_API_KEY 未配置")

    docs = [(d or "")[:_MAX_DOC_CHARS] for d in documents[:_MAX_DOCS]]
    body = {
        "model": _MODEL,
        "input": {"query": query, "documents": docs},
        "parameters": {
            "return_documents": False,
            # 显式传 top_n：不同版本默认值不一样，别靠默认
            "top_n": min(top_n or len(docs), len(docs)),
        }
    }
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(
                _RERANK_URL,
                headers={"Authorization": f"Bearer {_API_KEY}"},
                json=body,
            )
            # resp 是 httpx.Response 对象
    except httpx.RequestError as e:
        raise RerankUnavailable(f"请求失败 {type(e).__name__}: {e}") from e
    if resp.status_code != 200:
        raise RerankUnavailable(f"HTTP {resp.status_code}: {resp.text[:200]}")

    try:
        results = resp.json()["output"]["results"]
        return [(int(r["index"]), float(r["relevance_score"])) for r in results]

    except (KeyError, TypeError, ValueError) as e:
        raise RerankUnavailable(f"响应格式异常: {resp.text[:200]}") from e
