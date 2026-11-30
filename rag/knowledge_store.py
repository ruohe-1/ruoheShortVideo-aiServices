"""Qdrant 知识库读写存储层
负责把文本切块->向量化->写入 Qdrant/ 按向量检索 / 删除 / 健康检查
和 Milvus 版的差别只有 3 处，上层业务代码不用动：
1. 没有 schema：建 collection 时给 size + distance 就够；
2. point id 只能是 uint64 或 UUID，所以用 uuid5 从 "source:source_id:chunk" 确定性生成，
   幂等性不变，只是 id 不可读——可读信息全放 payload；
3. 本地模式（path=）是 numpy 暴力检索，payload 索引不生效；
   改成 url= 连 server 后，同一份代码自动走 HNSW + 索引，一行不用改。
"""
import os
import threading
import time
import uuid

from dotenv import load_dotenv
from qdrant_client import QdrantClient,models
from rag.chunker import split_text
from rag.embedding import embed_texts

load_dotenv()
# rag 目录的上一层就是 ai-services，用它做基准，跟启动目录无关
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QDRANT_URL = (os.getenv("QDRANT_URL") or "").strip() #  server地址
QDRANT_PATH = os.getenv("QDRANT_PATH", "./data/qdrant_ruohe") # 本地模式的数据目录
if not os.path.isabs(QDRANT_PATH): # 如果不是绝对路径 改为绝对路径
    QDRANT_PATH = os.path.normpath(os.path.join(_BASE_DIR, QDRANT_PATH))
COLLECTION = os.getenv("QDRANT_COLLECTION","ruohe_knowledge") # 集合名称 类似表名
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", 1024))
# 固定命名空间：同一个 (source, source_id, chunk_index) 永远算出同一个 UUID
_ID_NAMESPACE = uuid.UUID("0f5b8f0e-6c1c-4c2e-9a51-3b2f4c8d9e01") # UUID 命名空间 确保后续uuid5(namespace,name)生成一样的uuid 天然去重 重复时会覆盖

_client = None # 全局单例
_init_lock = threading.Lock()

def _point_id(source: str,source_id,chunk_index: int) -> str:
    """
    确定性ID: 重复写同一块不会产生第二条数据
    :param source: 来源类型 "video"
    :param source_id: 业务主键
    :param chunk_index: 第几块
    :return: UUID字符串
    """
    return str(uuid.uuid5(_ID_NAMESPACE, f"{source}:{source_id}:{chunk_index}"))

def _source_filter(source: str,source_id) -> models.Filter:
    """
    按来源类型跟来源ID定位一个文档的全部块
    注意 source_id 统一转字符串：payload 里存的是 keyword，
    如果一处存 int 一处存 str，过滤会静默匹配不到。
    :param source: 来源类型
    :param source_id: 业务主键
    :return: Filter对象
    """
    return models.Filter(must=[ #models.Filter qDrant过滤语法 must表示所有条件都得满足
        models.FieldCondition(key="source",match=models.MatchValue(value=source)),# 匹配source字段的值
        models.FieldCondition(key="source_id",match=models.MatchValue(value=str(source_id))),# 匹配source_id字段的值
    ])

def _ensure_collection(client: QdrantClient) -> None:
    """
    建立集合+索引 幂等如果已存在则返回 不重复建
    :param client: QdrantClient对象
    :return: None
    """
    #建集合得两样东西 向量维度跟距离度量(余弦相似度)
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE),
    )
    # server 上这三个索引能把过滤提速几十倍；本地模式是 no-op 并打 warning，正常
    for field, schema in (
        ("video_id",  models.PayloadSchemaType.INTEGER),
        ("source",models.PayloadSchemaType.KEYWORD),
        ("source_id",models.PayloadSchemaType.KEYWORD)
    ):
        try:
            client.create_payload_index(COLLECTION,field,field_schema=schema)
        except Exception as e:
            print(f"[rag] payload 索引 {field} 创建失败（本地模式可忽略）: {e}")
    print(f"[rag] 已创建 collection {COLLECTION} (dim={EMBEDDING_DIM})")

def get_client() ->QdrantClient:
    """
    进程内单例。本地模式的目录锁是独占的 所以只能有一个进程打开
    :return: QdrantClient对象
    """
    global _client
    if _client is not None:
        return _client
    # 双重检查锁
    with _init_lock:
        if _client is None: # 空时加锁 非空直接返回不加锁(避免每次都调用枪锁)
            if QDRANT_URL: # 双重检查 防止其他线程在锁内创建了客户端
                client = QdrantClient(url=QDRANT_URL) #连server HNSW+索引
            else: # url为空 本地模式 建目录 本地嵌入(numpy暴力扫描)
                os.makedirs(os.path.dirname(os.path.abspath(QDRANT_PATH)), exist_ok=True) #去绝对路径的父目录
                client = QdrantClient(path=QDRANT_PATH)
                _ensure_collection(client)
            _client = client
        return _client

def delete_source(source: str,source_id) -> int:
    """
    删掉某个来源的全部块。视频被删、下架时调用
    :param source: 来源类型 "video"
    :param source_id: 业务主键
    :return: 删除的块数
    """
    client = get_client()
    client.delete(COLLECTION,
                  points_selector=models.FilterSelector(filter=_source_filter(source, source_id)))
    # 返回值写死 0——没有返回实际删除条数（Qdrant 的 delete 默认不返回删除计数，要拿计数得先 count 再删，
    # 或看返回的 operation 结果）。这里留了 0 作为"接口形状
    _invalidate_bm25()
    return 0

def save_source(
        source: str,
        source_id,
        chunks: list[str],
        vectors: list[list[float]],
        *,
        title: str = "",
        video_id: int = 0,
        task_id: str | None = "",
        author_name: str = "",
) -> int:
    """
    整源覆盖写：先删后写,保证幂等性
    :param source: 来源类型 "video"
    :param source_id: 业务主键
    :param chunks: 文本块列表
    :param vectors: 嵌入向量列表
    :param title: 标题
    :param video_id: 视频ID
    :param task_id: 任务ID
    :param author_name: 作者名
    :return: 写入的块数
    """
    if len(chunks) != len(vectors):
        raise ValueError("chunks 和 vectors 的长度必须相等")
    client = get_client()
    delete_source(source,source_id)
    if not chunks:
        return 0

    now = int(time.time() * 1000) # 当前时间毫秒 写进updated_at
    points = [] # 存储点结构体
    for i,(content,vector) in enumerate(zip(chunks,vectors)): # zip函数 同时遍历两个列表
        points.append(models.PointStruct(
            id=_point_id(source,source_id,i),# 确定性ID: 重复写同一块不会产生第二条数据
            vector=vector,
            payload={
                "content": content, # 检索命中后返回给大模型的内容
                "title": title[:500], # 标题
                "source": source, # 来源类型
                "source_id": str(source_id), # 业务主键
                "video_id": int(video_id or 0), # 视频ID
                "task_id": task_id or "", # 任务ID
                "chunk_index": i, # 块索引
                "author_name": author_name[:200], # 作者名
                "updated_at": now,
            }
        ))
    client.upsert(COLLECTION, points=points)
    _invalidate_bm25()
    return len(points)

#上层调用的入口 先切块 切不出就删掉旧数据 批量向量化 批量写入
async def index_source(
        source: str,
        source_id,
        content: str,
        *,
        title: str = "",
        video_id: int = 0,
        task_id: str | None = "",
        author_name: str = "",
) -> int:
    """
    切块 → 向量化 → 覆盖写入。content 由 Java 拼好，Python 不认识业务表。
    :param source: 来源类型 "video"
    :param source_id: 业务主键
    :param content: 文本内容
    :param title: 标题
    :param video_id: 视频ID
    :param task_id: 任务ID
    :param author_name: 作者名
    :return: 写入的块数
    """
    chunks = split_text(content) # 切块
    if not chunks: # 如果没有块
        delete_source(source,source_id) # 删掉该来源的全部块
        return 0
    vectors = await embed_texts(chunks) # 向量化
    return save_source(source,source_id,chunks,vectors,title=title,video_id=video_id,
                       task_id=task_id,author_name=author_name)

#向量检索
def search(
        query_vector: list[float],
        top_k: int = 5,
        min_score: float = 0.0,
        *,
        source: str | None = None,
        video_id: int | None = None,
) -> list[dict]:
    """
    向量检索 cosine下 score越大越像 0-1
    min_score 是兜底：低于阈值的宁可返回空，也别拿不相关内容去喂模型。
    :param query_vector: 查询向量
    :param top_k: 返回的最相似向量数量
    :param min_score: 返回的最小相似度
    :param source: 来源类型
    :param video_id: 视频ID
    :return: 检索结果列表，每个元素是一个字典，包含 score 和 payload
    """
    must = []
    if source: # 动态拼接过滤条件
        must.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
    if video_id is not None:
        must.append(models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id)))

    res = get_client().query_points(
        COLLECTION,
        query=query_vector,
        limit=top_k,
        query_filter=models.Filter(must=must) if must else None,
        with_payload=True,
    )
    # 构造返回结果
    result: list[dict] = []
    # 遍历检索结果
    for p in res.points:
        # 计算分数
        score = float(p.score)
        if score < min_score:
            continue
        # 获取 payload
        payload = p.payload or {}
        # 构造返回结果
        result.append({
            "id": str(p.id),
            "score": round(score,4),
            "content": payload.get("content",""),
            "title": payload.get("title", ""),
            "source": payload.get("source", ""),
            "source_id": payload.get("source_id", ""),
            "video_id": payload.get("video_id", 0),
            "task_id": payload.get("task_id", 0),
            "chunk_index": payload.get("chunk_index", 0),
            "author_name": payload.get("author_name", ""),
        })

    return result

def status() -> dict:
    """
    给 /internal/knowledge/status 用的健康检查
    :return: 健康检查结果
    """
    client = get_client()
    try:
        row_count = client.count(COLLECTION, exact=True).count
    except Exception as e:
        row_count = -1
        print(f"[rag] 知识库状态检查失败: {e}")
    return {
        "collection": COLLECTION,
        "uri": QDRANT_URL or QDRANT_PATH,
        "mode": "server" if QDRANT_URL else "local",
        "dim": EMBEDDING_DIM,
        "rowCount": row_count,
    }

def _invalidate_bm25() -> None:
    """
    通知BM25内存索引失效
    延迟 import + 吞异常 还没装 jieba（RAG_HYBRID=0）时这里不能报错，
    更不能因为 BM25 缓存的问题让写入失败。
    :return:
    """
    try:
        from rag import bm25
        bm25.invalidate()
    except Exception:
        pass









