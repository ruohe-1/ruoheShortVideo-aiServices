"""
BM25关键词检索

为什么自己写，不用 rank_bm25：
1. 中文必须先分词，jieba 才是关键；rank_bm25 只是 100 多行算法，
   自己写能顺手修掉它在小语料上的硬伤（见 IDF 那段注释）；
2. 需要复用 Qdrant 里的 payload（id/source/title），外部库还得自己套一层。

语料规模：几十到一两万块。全量 scroll 进内存，写操作置脏、下次查询重建。
到十万块以上再换 Qdrant server 的原生稀疏向量，这个接口不用改。
"""

import math
import os
import re
import threading
from collections import Counter

import numpy as np
from dotenv import load_dotenv

load_dotenv()
# 词频饱和度 一个词出现 10 次和 100 次，得分的差距不会很夸张，防止恶意堆砌关键词
K1 = float(os.getenv("RAG_BM25_K1","1.5"))
# 平均长度占比 页内词频占比越小，得分越低，防止恶意堆砌关键词
B = float(os.getenv("RAG_BM25_B","0.75"))

_load_lock = threading.Lock()
_dirty = True #脏标记 True 表示数据变了，需要重建索引
_docs: list[dict] = []
_postings: dict[str, list[tuple[int, int]]] = {} # 词 -> [(文档下标, 词频)] 倒排索引
_lens: np.ndarray = np.zeros(0, dtype=np.float32) # 记录每篇文档分了多少个词（文档长度），用于后续算分数
_idf: dict[str, float] = {} # 词 -> IDF 值 记录每个词的权重（IDF）
_avg_len = 1.0 # 所有文档的平均长度。

# 单字和高频虚词对中文检索只有噪声
_STOP = {
    "的", "了", "和", "是", "在", "我", "有", "就", "不", "人", "都", "一", "上", "也",
    "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "这", "那",
    "怎么", "什么", "如何", "可以", "一个", "我们", "你们", "他们", "吗", "呢", "吧",
    "啊", "呀", "以及", "或者", "但是", "还是", "这个", "那个",
}

def invalidate() -> None:
    """
    写/删之后调用。不立刻重建：检索是低频操作，懒加载更划算。检索的时候再触发
    :return:
    """
    global _dirty
    _dirty = True

def _tokenize(text: str) -> list[str]:
    """
    分词
    :param text:  文本
    :return:  分词结果
    """
    import jieba # 延迟导入：首次分词要加载词典（约 1 秒），别拖慢服务启动
    out = []
    for w in jieba.cut_for_search((text or "").lower()):
        w = w.strip()
        # 单字噪声太大（"的""了""画"），中文检索基本不需要 长度小于 2 的词（单字）、停用词、纯标点符号，统统扔掉
        if len(w) < 2 or w in _STOP or re.fullmatch(r"[\w_]+", w):
            continue
        out.append(w)
    return out

def _load() -> None:
    """
    构建索引
    :return:
    """
    global _docs,_postings,_idf,_lens,_avg_len,_dirty
    from rag import knowledge_store as ks # 延迟导入，避免循环 import
    with _load_lock: #上锁
        if not _dirty and _docs:
            return  # 双重检查锁：如果没脏且已有数据，直接返回

        points = [] # 存储从 Qdrant 拉取的全量数据
        offset = None
        # 1. 从 Qdrant 拉取全量数据
        while True:
            # 分页拉取 每次 1000 条，不带向量（省内存），只要 payload
            batch,offset = ks.get_client().scroll(
                ks.COLLECTION,limit=1000,offset=offset,
                with_payload=True,with_vectors=False
            )
            points.extend(batch)
            if offset is None:
                break
        # 2. 清洗与构建倒排表
        docs: list[dict] = [] # 存储清洗后的文档数据
        tokens: list[list[str]] = [] # 存储分词结果
        for p in points:
            pl = p.payload or {}
            content = pl.get("content") or ""
            if not content:
                continue
            # 把 payload 存进 docs 列表
            docs.append({
                "id": str(p.id),
                "content": content,
                "title": pl.get("title", ""),
                "source": pl.get("source", ""),
                "source_id": pl.get("source_id", ""),
                "video_id": pl.get("video_id", 0),
                "task_id": pl.get("task_id", ""),
                "chunk_index": pl.get("chunk_index", 0),
                "author_name": pl.get("author_name", ""),
            })
            #把标题也拼进索引 同一个词出现在标题里，等于在这块文档里多一次词频
            # 而且标题天然短，BM25 的长度归一化会自动给它加权
            tokens.append(_tokenize(f"{pl.get('title','')} {content}")) # 这是一个技巧，因为标题很短但极其重要，拼在一起后，BM25 的长度归一化公式会自动给标题里的词加权

        postings: dict[str,list[tuple[int, int]]] = {}
        for i,toks in enumerate(tokens): # i 是文档下标，toks 是分词结果
            for t,tf in Counter(toks).items(): # 利用 Counter 统计每个词在这个文档里的出现次数（tf），然后塞进 postings 字典里
                #t 是词，tf 是词频
                postings.setdefault(t, []).append((i, tf))
        # Lucene 风格 IDF(逆文档频率)：log(1 + (N-df+0.5)/(df+0.5))，恒大于 0。
        # 经典 BM25 的 log((N-df+0.5)/(df+0.5)) 在小语料上会变负：
        # 一个词出现在半数以上文档里，包含它的文档反而被扣分——十几条数据的库上非常致命。
        # 上一层 log(1 + ...)，保证了 IDF 恒大于 0。这对小语料库（刚上线的系统）极其关键
        n = len(docs)
        # idf 字典，记录每个词的 IDF 值
        idf = {t: math.log(1 + (n - len(v) + 0.5) / (len(v) + 0.5)) for t, v in postings.items()} # IDF 值 t 是词，v 是这个词出现的文档列表[(0, 2), (5, 1)]
        # 计算每个文档的分词长度 每个文档到底被切分成了多少个词。
        #np.array(..., dtype=np.float32)：把 Python 的普通列表转成 NumPy 的浮点型数组 用np.float32因为
        # 后续计算 BM25 分数时会有大量的除法运算（dl / _avg_len），用浮点数算得准，而且 float32 比默认的 float64 省一半内存。
        # 转成 NumPy 数组也是为了方便后续做向量化计算
        lens = np.array([len(t) for t in tokens],dtype=np.float32)
        # 计算平均长度，用于后续的长度归一化
        avg = float(lens.mean()) if n else 1.0

        _docs,_postings,_idf,_lens,_avg_len = docs,postings,idf,lens,(avg or 1.0)
        _dirty = False
        print(f"[rag] BM25 索引已构建: {n} 块 / {len(postings)} 个词")


def search(query: str,top_k:int = 20) -> list[dict]:
    """
    返回按 BM25 分降序的块，字段和 knowledge_store.search 对齐。

    score 是本条的关键词分，vec_score 固定 0，让融合层知道"这条只有词面分"。
    :param query: 查询
    :param top_k: 返回前几条
    :return: 检索结果
    """
    if _dirty or not _docs:
        _load() # 懒加载：如果脏了，先重建

    terms = set(_tokenize(query))
    if not terms or not _docs:
        return []

    scores = np.zeros(len(_docs),dtype=np.float32)  # 初始化所有文档得分为 0
    for t in terms:# 遍历查询词
        idf_t = _idf.get(t)
        if idf_t is None:
            continue # 如果这个词在库里没有，跳过
        for i,tf in _postings[t]: # 遍历包含这个词的文档 i是文档下标，tf 是词频
            dl = _lens[i]   # 该文档的长度(分词数量)
            # BM25 公式分母
            denom = tf + K1 * (1 - B + B * dl / _avg_len) #BM25分母 词频 + K1 * (1 - B + B * 文档长度 / 所有文档平均长度)
            # 累加得分
            scores[i] += idf_t * tf * (K1 + 1) / denom # BM25公式分子 IDF * 词频 * (K1 + 1) / 分母

    # 找到得分大于 0 的文档下标数组
    idx = np.flatnonzero(scores > 0)
    if idx.size == 0:
        return []
    # 将数组代入取出分数 然后取负降序 np.argsort取降序后的索引
    order = idx[np.argsort(-scores[idx])][:top_k]  # 降序排序，截取 Top K
    out = []
    for i in order:
        h = dict(_docs[int(i)])
        h["score"] = round(float(scores[i]), 4)
        h["vec_score"] = 0.0 # 固定 0，让融合层知道"这条只有词面分" _rrf_fuse() 和降级逻辑无缝衔接。RRF 在融合时知道这是 BM25 通道，没有向量分
        h["bm25_score"] = h["score"]
        out.append(h)
    return out