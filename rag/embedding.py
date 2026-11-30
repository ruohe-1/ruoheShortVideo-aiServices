"""向量化
这里用云模型做嵌入
两个必须记住的限制：
1. 兼容模式下一次最多 10 条，超过直接 400，所以要分批。
2. dimensions 必须和 qdrant 表里的 dim 一致，这里强制校验，防止改了 .env 忘了重建表。
"""
import asyncio
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL","text-embedding-v4")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", 1024))
BATCH_SIZE = 10 # 批处理上限
RETRY = 3 # 重试次数

_client: AsyncOpenAI | None = None

# 获取客户端
def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("BASE_URL"),
        )
    return _client

async def _embed_batch(batch: list[str]) -> list[list[float]]:
    """
    单批嵌入, 失败指数退避重试
    :param batch: 分块后的文本列表
    :return: 嵌入向量列表
    """
    last_error = None
    for attempt in range(RETRY):
        try:
            resp = await _get_client().embeddings.create(
                model=EMBEDDING_MODEL,
                input=batch,
                dimensions=EMBEDDING_DIM,
                encoding_format="float",
            )
            # 返回的向量列表是按输入顺序返回的 但是不保证顺序之外的东西
            vectors = [d.embedding for d in resp.data]
            for v in vectors:
                if len(v) != EMBEDDING_DIM:
                    raise ValueError(
                        f"向量维度不一致: 期望 {EMBEDDING_DIM}, 实际 {len(v)}。"
                        f"改了 EMBEDDING_DIM 就必须换 collection 重建索引。"
                    )
            return vectors
        except Exception as e:
            last_error = e
            if attempt < RETRY - 1:
                await asyncio.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"向量化失败: {last_error}")

async def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    多批嵌入, 自动分批
    :param texts: 文本列表
    :return: 嵌入向量列表
    """
    if not texts:
        return []
    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        vectors.extend(await _embed_batch(texts[i:i + BATCH_SIZE]))
    return vectors

async def embed_query(text: str) -> list[float]:
    """
    检索时只向量化一条 单独留个入口 方便以后加query 改写/缓存
    :param text:  查询文本
    :return: 向量
    """
    return (await embed_texts([text]))[0]