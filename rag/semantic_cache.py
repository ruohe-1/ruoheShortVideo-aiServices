"""
语义缓存：问题意思一样的就直接回放上一次的答案,不再走大模型

建在qdrant而不是redis：
判意思一样要比向量,而向量库已经在qdrant了 多开一个collection等于多一个缓存 不引入新依赖？后续还是改redis吧
三条边界：
  1. 按 user_id 隔离：A 的答案绝不回放给 B
  2. 按画像指纹 ctx 隔离：长期画像变了，旧答案就不再命中（否则画像更新了还在用老答案）
  3. 只缓存"走 agent 的轮次"：规则直答本来就是 0 成本，个性化工具（get_my_stats）的结果不该被缓存
"""
import os
import time
import uuid
from dotenv import load_dotenv

from qdrant_client import models

from rag import knowledge_store as ks

from rag.embedding import embed_query
load_dotenv()

COLLECTION = os.getenv("CACHE_COLLECTION","ruohe_answer_cache")
DIM = int(os.getenv("EMBEDDING_DIM", 1024))
# 命中阈值：0.92 偏保守（几乎只有措辞完全一样才命中），演示时可以调到 0.90 看效果
MIN_SCROE = float(os.getenv("CACHE_MIN_SCORE",0.92))
#缓存多久：同一条问题的答案一天内还有效
TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", 86400))
ENABLED = os.getenv("CACHE_ENABLED","1") == "1"

#和知识库共用同一个固定 namespace，point id 才是稳定的
_NS = uuid.UUID("0f5b8f0e-6c1c-4c2e-9a51-3b2f4c8d9e01")

def _client():
    # 复用 knowledge_store 的单例：本地模式（path）同一目录只能有一个 QdrantClient
    return ks.get_client()

def _ensure_collection():
    """
    确保集合存在
    :return:
    """
    client = _client()
    try:
        if client.collection_exists(COLLECTION):
            return
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=DIM,distance=models.Distance.COSINE),
        )
    # 本地模式不支持 payload 索引，忽略即可（server 模式才真正生效）
        try:
            client.create_payload_index(COLLECTION,"user_id",
                                        field_schema=models.PayloadSchemaType.INTEGER)
            client.create_payload_index(COLLECTION,"ctx",
                                        field_schema=models.PayloadSchemaType.KEYWORD)

        except Exception:
            pass
        print(f"[cache] 已创建语义缓存 collection: {COLLECTION}")
    except Exception as e:
        print(f"[cache] 初始化缓存 collection 失败（按未启用处理）: {e}")


def _ctx(profile: str) -> str:
    """
    画像指纹 画像变的时候 缓存自动失效
    :param profile: 画像
    :return: 新指纹
    """
    import hashlib
    return hashlib.md5((profile or "").encode("utf-8")).hexdigest()[:8]


def _point_id(user_id: int,question: str) -> str:
    # 同一用户问同一句 → 同一 id → upsert 覆盖，天然去重，不会越攒越多
    return str(uuid.uuid5(_NS, f"cache:{user_id}:{question.strip()}"))

async def lookup(user_id: int,question: str,profile: str = "") -> dict | None:
    """
    查询缓存 异常当做未命中 绝不因为缓存把主流程搞挂
    :param user_id: 用户id
    :param question: 问题
    :param profile: 画像
    :return: 缓存结果
    """
    if not ENABLED:
        return None
    try:
        _ensure_collection()
        vec = await embed_query(question)
        res = _client().query_points(
            COLLECTION,
            query=vec,
            limit=1,
            query_filter=models.Filter(must=[
                models.FieldCondition(key="user_id",match=models.MatchValue(value=int(user_id))),
                models.FieldCondition(key="ctx",match=models.MatchValue(value=_ctx(profile)))
            ]),
            with_payload=True
        )
        if not res.points:
            return None

        p = res.points[0]
        score = float(p.score)
        if score < MIN_SCROE: # 未命中阈值
            return None
        payload = dict(p.payload or {})
        created = int(payload.get("created_at", 0))
        if time.time() - created > TTL_SECONDS: # 有效期过期
            return None

        payload["score"] = round(score,4)
        return payload
    except Exception as e:
        print(f"[cache] 查询失败，按未命中处理: {e}")
        return None

async def save(user_id: int,question: str,profile: str,answer: str,
               tool_event: list,model_name: str = "") -> None:
    """
    保存缓存 同样吞掉所有异常 缓存写失败不该影响用户已经看到的答案
    :param user_id: 用户id
    :param question: 问题
    :param profile: 画像
    :param answer: 答案
    :param tool_event: 工具事件
    :param model_name: 模型名称
    :return:
    """
    if not ENABLED:
        return
    if not answer or len(answer) < 40: # 太短的回答通常是"没查到"之类的兜底话术，缓存它没意义
        return
    PERSONAL_TOOLS = {"get_my_stats"}
    for ev in (tool_event or []):
        if ev.get("type") == "tool_end" and (ev.get("data") or {}).get("name") in PERSONAL_TOOLS:
            return
    # 含时效性表述的答案不该缓存
    TIME_WORDS = ("今天","最新","刚刚","现在","本周","本月","近期")
    if any(w in answer for w in TIME_WORDS):
        return
    try:
        _ensure_collection()
        vec = await embed_query(question)
        _client().upsert(
            COLLECTION,
            points=[models.PointStruct(
                id=_point_id(user_id,question),
                vector=vec,
                payload={
                    "user_id": int(user_id),
                    "ctx": _ctx(profile),
                    "question": question[:500],
                    "answer": answer[:4000],
                    # 工具轨迹一起存：命中时连"搜索过什么"的气泡和视频卡片都能回放
                    "tool_events": tool_event[-8:],
                    "model": model_name,
                    "created_at": int(time.time())
                }
            )]
        )
    except Exception as e:
        print(f"[cache] 写入失败: {e}")

async def invalidate(user_id: int,question: str) -> bool:
    """
    点踩时删除这条缓存 point id 由 user_id+问题算出来，不用查向量
    :param user_id: 用户id
    :param question: 问题
    :return:
    """
    try:
        _client().delete(
            COLLECTION,
            points_selector=models.PointIdsList(points=[_point_id(user_id,question)])
        )
        return True
    except Exception as e:
        print(f"[cache] 失效失败: {e}")
        return False

def stats() -> dict:
    """
    给 /internal/cache/stats：条数、阈值、TTL
    :return:  状态结果字典
    """
    try:
        _ensure_collection()
        client = _client()
        return {
            "enabled": ENABLED,
            "count": client.count(COLLECTION, exact=True).count,
            "minScore": MIN_SCROE,
            "ttlSeconds": TTL_SECONDS,
            "collection": COLLECTION
        }
    except Exception as e:
        return {"enabled": ENABLED, "count": 0, "error": str(e)}

def clear() -> dict:
    """
    清空缓存
    :return:
    """
    try:
        _client().delete_collection(COLLECTION)
        _ensure_collection()
        return {"cleared": True}
    except Exception as e:
        return {"cleared": False, "error": str(e)}
