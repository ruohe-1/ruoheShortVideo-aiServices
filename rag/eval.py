"""RAG召回评测：算召回率和负样本误召回 用来定 RAG_MIN_SCORE

为什么走 HTTP 而不是直接 import knowledge_store：
1. Qdrant 本地模式是独占锁，脚本开库会和服务抢文件锁；
2. 走 HTTP 等于走生产路径（embedding + 检索 + 流程完全一致），评测才有意义。
"""

import argparse
import asyncio
import json
import os
import sys

import httpx
from dotenv import load_dotenv
load_dotenv()

BASE_URL = os.getenv("PYTHON_BASE_URL", "http://127.0.0.1:8000")
INTERNAL_TOKEN = os.getenv("INTERNAL_TOKEN", "")
VEC_MIN = float(os.getenv("RAG_MIN_SCORE", "0.40"))
RESCUE_MIN = float(os.getenv("RAG_RERANK_RESCUE_MIN", "0.15"))

# 这些阈值都要试一遍，最后挑拐点 扫的是"救援阈值"，主闸门固定在 VEC_MIN
THRESHOLDS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

HEADERS = {"X-Internal-Token": INTERNAL_TOKEN}

async def _get(client: httpx.AsyncClient, path: str,params: dict | None = None):
    resp = await client.get(f"{BASE_URL}{path}", params=params, headers=HEADERS,timeout=60)
    if resp.status_code != 200:
        sys.exit(f"请求 {path} 失败 HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()

def _matches(hit: dict, expect: list[str]) -> bool:
    """
    命中判定： source:sourceId精确相等 或者标题里包含 expect 中的任何一个
    :param hit: 评测集key
    :param expect: 期望的sourceId列表
    :return: 是否命中
    """
    sid = f"{hit.get('source')}:{hit.get('source_id')}"
    title = hit.get('title') or ""
    # 匹配：source:sourceId精确相等 或者标题里包含 expect 中的任何一个
    return any(e == sid or (e and e in title) for e in expect)

def _gate(h: dict,rescue_th: float) -> bool:
    """
    和生产完全一致的双闸门：向量分够 → 过；否则看 rerank 分够不够。
    :param h: 文档
    :param rescue_th: 救援阈值
    :return: true False
    """
    return h.get("vec_score",h.get("score",0.0)) >= VEC_MIN or h.get("rerank_score",0.0) >= rescue_th

def _pick_threshold(rows: list[dict]) -> float:
    """
    选阈值：优先误召回为 0 的那一档里 recall 最高的；都做不到就取 recall 最高的
    :param rows: 评测集key
    :return: 最佳阈值
    """
    zero_fp = [r for r in rows if r["fp"] == 0] # 先保证误召回为 0 的那一档
    pool = zero_fp or rows # 如果没有误召回为 0 的那一档，就用全部数据
    best = max(pool, key=lambda r: (r["recall"], -r["threshold"]))# 选 recall 最高的那一档
    return best["threshold"]

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file",default=os.path.join(os.path.dirname(__file__), "eval_questions.json"))
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    #读取评测集
    with open(args.file, "r", encoding="utf-8") as f:
        cases = json.load(f) # 评测集 list 每个元素是dict

    topK = max(1,args.topk)
    positives = sum(1 for c in cases if c["expect"]) # 正例数量
    negatives = len(cases) - positives # 负例数量

    # 测试
    async with httpx.AsyncClient() as client:
        stats = await _get(client,"/internal/knowledge/stats")
        print(f"知识库: {stats.get('data')}")
        print(f"题目: {len(cases)} 条（正样本 {positives}，负样本 {negatives}），recall@{topK}\n")

        results = [] # 测试结果 list，每个元素是(题目dict, 命中list) 的元组
        for i,case in enumerate(cases,1):
            # 阈值在本地算：一次取回 10 条，后面 8 个阈值复用，不用重复 embedding
            data = await _get(client,"/internal/knowledge/search",{
                "q": case["question"],
                "topK": max(topK, 10),
                "minScore": 0.0,
            })
            hits = data.get("hits") or []
            results.append((case,hits)) # 测试结果 list，每个元素是(题目dict, 命中list) 的元组
            best = hits[0]["score"] if hits else 0.0 # 最好分数(开启rerank情况下 第一位不一定是最高分了)
            best_vec = max((h.get("vec_score", 0.0) for h in hits), default=0.0)
            best_rr = max((h.get("rerank_score", 0.0) for h in hits), default=0.0)
            print(f"[{i}/{len(cases)}] {case['question'][:26]:<26} "
                  f"取回 {len(hits)} 条，最高 cosine {best_vec:.3f} / rerank {best_rr:.3f}")

    print("\n救援阈值    recall@5    负样本误召回    平均命中条数")
    print("-" * 52)
    rows = []
    for th in THRESHOLDS: #阈值扫描
        pos_hit = neg_fp = total_hits = 0
        for case,hits in results:
            # 统计
            kept = [h for h in hits if _gate(h, th)][:topK]
            # 该阈值下命中条数
            total_hits += len(kept)
            # 该阈值下正样本命中条数
            if case["expect"]:
                pos_hit += 1 if any(_matches(h,case["expect"]) for h in kept) else 0
            else: # 负样本误召回
                neg_fp += 1 if kept else 0
        # 正召回率
        recall = pos_hit / positives if positives else 0.0
        # 负误召回
        fp = neg_fp / negatives if negatives else 0.0
        rows.append({"threshold": th, "recall": recall, "fp": fp})
        print(f"{th:.2f}    {recall:6.1%}      {fp:10.1%}        {total_hits / len(results):.2f}")

    suggest = _pick_threshold(rows)
    print(f"\n建议救援阈值: {suggest:.2f}（写回 RAG_RERANK_RESCUE_MIN；RAG_MIN_SCORE 保持 0.40 不要动）")

    #排序质量：rerank 到底值不值
    n_pos = sum(1 for c in cases if c["expect"]) # 正样本数量
    print("\n排序质量")
    for name,key in (("cosine","vec_score"),("rerank","rerank_score")): # 循环两轮 name="cosine" key="vec_score" name="rerank" key="rerank_score"
        if not any(key in h for _,hits in results for h in hits):
            continue #扫一遍全部候选块，看**有没有任意一块包含这个分数字段**。没有就跳过这个指标的计算
        top1 = 0 # 正确结果排在第1位的次数
        mrr = 0.0 # 累加MRR的分子（累加1/pos）
        for case,hits in results:
            if not case["expect"]:
                continue
            ranked = sorted(
                [h for h in hits if _gate(h, RESCUE_MIN)],
                key=lambda h: h[key], reverse=True
            )[:topK]
            for pos,h in enumerate(ranked,1):
                if _matches(h, case["expect"]):
                    mrr += 1.0 / pos #是正样本并且是正确答案才加分
                    top1 += 1 if pos == 1 else 0 #是正样本并且是正确答案排第一位才加1
                    break
        print(f"{name}  top1 {top1}/{n_pos}   MRR@{topK} {mrr / n_pos:.3f}")



    #逐题明细：只看当前生效阈值，方便定位是哪道题挂了
    current = float(os.getenv("RAG_MIN_SCORE","0.40"))
    print(f"\n=== 当前 RAG_MIN_SCORE={current} 的逐题结果 ===")
    for case,hits in results:
        kept = [h for h in hits if _gate(h,RESCUE_MIN)][:topK]
        # 命中正样本 ok 是布尔值 ok Ture kept非空并且命中 ok flase 表示kept空或者有内容但为命中 负样本是ok = not kept
        ok = any(_matches(h, case["expect"]) for h in kept) if case["expect"] else not kept
        # if not ok: # 只有错的题进来 正样本情况下是 内容未命中或者没召回 负样本情况下是 负样本误召回 kept非空
        #     if not kept:
        #         print(f"未命中: {case['question']}")
        #     for h in kept:
        #         print(f"       {h['score']:.3f} {h.get('source')}:{h.get('source_id')} 《{h.get('title')}》")
        print(f"{'OK  ' if ok else 'MISS'} {case['question']}")

if __name__ == "__main__":
    asyncio.run(main())