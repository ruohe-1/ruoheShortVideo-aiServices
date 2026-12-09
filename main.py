import hmac
import os
from contextlib import asynccontextmanager
import threading
from dotenv import load_dotenv
load_dotenv()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from agents import Ruohe_agents
from schemes.AuditRequest import auditRequest
from schemes.AuditResult import auditResult
from schemes.ChatResponse import chatResponse
from schemes.ChatRequest import chatRequest
from agents.MutilAgentNode import assist_graph
from schemes.AssistRequest import assistRequest
from schemes.AssistResult import assistResult
from utils.langfuse_client import get_langfuse_handler
from schemes.AssistantChat import (assistantChatRequest,assistantChatResponse,
                                   assistantSummaryRequest,assitantSummaryResponse,
                                   assistantProfileRequest,assistantProfileResponse)
from agents.AssistantAgent import assistantChat,assistantChatStream,summarizeWindow,buildProfile
from fastapi import FastAPI,Request
from fastapi.responses import StreamingResponse

from fastapi import Depends,Header,HTTPException
from rag import knowledge_store, semantic_cache

from rag.retrieval import search as retrieval
from rag.semantic_cache import stats as cache_stats,clear as cache_clear
from schemes.Knowledge import knowledgeUpsertRequest, knowledgeDeleteRequest



INTERNAL_TOKEN = os.getenv("INTERNAL_TOKEN", "")


langfuse_handler = get_langfuse_handler()
# 插件开发中，由于请求来自浏览器扩展环境，必须正确配置 CORS
#无需配置 只被java端调用
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # 生产环境建议指定插件的 ID 或具体域名
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ========== startup：服务接收请求之前执行 ==========
    print("warmup 启动预热")
    from method.QuickFilter import _get_ocr,_load_nsfw_model
    threading.Thread(target=_get_ocr, daemon=True).start()
    threading.Thread(target=_load_nsfw_model, daemon=True).start()

    yield   # 服务正常运行阶段
    print("服务退出，释放资源")

app = FastAPI(lifespan=lifespan)

# 鉴权
def verify_internal_token(
        x_internal_token: str = Header(default="",alias="X-Internal-Token")
) -> None:
    """
    内部接口鉴权. 用 compare_digest 做定长比较，避免时序侧信道。
    :param x_internal_token: 请求头中的口令
    :return:
    """
    print(f"[auth] got={repr(x_internal_token)} expect={repr(INTERNAL_TOKEN)}")
    if not INTERNAL_TOKEN or not hmac.compare_digest(x_internal_token, INTERNAL_TOKEN):
        raise HTTPException(status_code=401, detail="invalid internal token")


# 审核
@app.post("/audit", response_model=auditResult)
async def AiAudit(audit: auditRequest):
    return await Ruohe_agents.chat(audit)
# 聊天
@app.post("/chat",response_model=chatResponse)
async def AiChat(chat: chatRequest):
    return await Ruohe_agents.chatAgent(chat)
# 标题生成助手
@app.post("/assist",response_model=assistResult)
async def AiAssist(assist: assistRequest):
    state = {
        "video_url": assist.video_url,
        "video_core_text": assist.video_core_text or "",
        "retry_count": 0,
        "max_retries": assist.max_retries,
        "need_retry": False,
        "task_id": assist.task_id or "",
    }
    result = await assist_graph.ainvoke(
        state,
        config={"recursion_limit": 30,
                "callbacks": [langfuse_handler],
                "run_name":"assist_generate", # 在 Langfuse 里好找
                "metadata": {"video_url": assist.video_url}  # 也能附加自定义信息
                },
    )
    return assistResult(**result["final"])
    # print("========== [ASSIST] 初始 state ==========")
    # print(json.dumps(state, ensure_ascii=False, indent=2))
    # final_state = None
    # stream_mode="updates"：只看每个节点返回的增量
    # async for event in assist_graph.astream(
    #         state,
    #         config={"recursion_limit": 30},
    #         stream_mode="updates",
    # ):
    #     # event 格式：{ "node_name": { ...该节点返回的字段... } }
    #     for node_name, update in event.items():
    #         print(f"\n========== [NODE] {node_name} ==========")
    #         print(json.dumps(update, ensure_ascii=False, indent=2))
    #         final_state = update  # 只是拿来参考，不一定是全量
        # 拿全量最终 state 更保险：用 ainvoke 也行，这里只是演示流动
        # 或者直接用 graph.astream with stream_mode="values" 拿全量
    # result = await assist_graph.ainvoke(state, config={"recursion_limit": 30})
    # return assistResult(**result["final"])#

# Ai助手
@app.post("/assistant/chat",response_model=assistantChatResponse)
async def AiAssistantChat(req: assistantChatRequest):
    reply = await assistantChat(req)
    return assistantChatResponse(reply=reply)

#Ai助手 流式
@app.post("/assistant/chat/stream")
async def AiAssistantChatStream(req: assistantChatRequest, request: Request):
    return StreamingResponse(
        assistantChatStream(req,request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache",
                 "X-Accel-Buffering":"no",# 关掉 Nginx 等中间层的缓冲，否则会攒一大块才发出去，看起来就不"流"了
                 "Connection": "keep-alive"
                 }
    )

# 知识库
@app.post("/internal/knowledge/upsert")
async def knowledge_upsert(
        req: knowledgeUpsertRequest,
        _: None = Depends(verify_internal_token),
):
    """
    整源覆盖写： 同一个 sourceId 调 N 次，库里也只有一份
    先向量化、后删旧写新：如果 embedding 挂了，旧数据不会被误删。
    :param req: upsert 请求
    :param _: 鉴权结果
    :return:
    """
    try:
        chunks = await knowledge_store.index_source(
            source=req.source,
            source_id=req.sourceId,
            content=req.content,
            title=req.title,
            video_id=req.videoId,
            task_id=req.taskId,
            author_name=req.authorName,
        )
    except Exception as e:
        # 这里必须打日志：Java 那边只看到 503，不看日志根本不知道是 embedding 超时还是 Milvus/Qdrant 挂了
        print(f"[rag] upsert 失败 source={req.source} id={req.sourceId}: {e}")
        raise HTTPException(status_code=503, detail="知识库写入失败")

    print(f"[rag] upsert 成功 source={req.source} id={req.sourceId} chunks={chunks}")
    return {"ok": True, "chunks": chunks}

# 知识库删除
@app.post("/internal/knowledge/delete")
async def knowledge_delete(
        req: knowledgeDeleteRequest,
        _: None = Depends(verify_internal_token),
):
    """
    视频删除/下架时调用，清除它的块
    :param req: request
    :param _: 鉴权结果
    :return:
    """
    try:
        knowledge_store.delete_source(source_id=req.sourceId,
                                      source=req.source)

    except Exception as e:
        print(f"[rag] delete 失败 source={req.source} id={req.sourceId}: {e}")
        raise HTTPException(status_code=503, detail="知识库删除失败")

    return {"ok": True}

# 知识库状态
@app.get("/internal/knowledge/stats")
async def knowledge_stats(
        _: None = Depends(verify_internal_token)
):
    """
    健康检查：库在哪 多少块 什么维度
    :param _:
    :return:
    """
    return {"ok": True,"data": knowledge_store.status()}

# 知识库检索
@app.get("/internal/knowledge/search")
async def knowledge_search(
        q: str,
        topK: int = 5,
        minScore: float = 0.0,
        _: None = Depends(verify_internal_token)
):
    """
    调式用检索接口
    5.4 的 Agent 工具会直接调 knowledge_store.search（不绕 HTTP），
    这个接口是给你自己验证召回效果、以及 5.5 评测脚本用的。
    :param q: 查询
    :param topK: 召回数量K
    :param minScore: 召回分数阈值
    :param _:
    :return:
    """
    # vec = await embed_query(q)
    # hits = knowledge_store.search(vec,top_k=max(1,min(topK,20)),min_score=minScore)
    hits = await retrieval(q, top_k=max(1, min(topK, 20)), min_score=minScore)
    return {"ok": True,"hits": hits}


# 点踩时清空那一条语义缓存
@app.post("/internal/cache/invalidate")
async def cache_invalidate(req: dict,_: None = Depends(verify_internal_token)):
    ok = await semantic_cache.invalidate(int(req["userId"]),req["question"])
    return {"ok": ok}
# 语义缓存统计
@app.get("/internal/cache/stats")
async def internal_cache_stats(_: None = Depends(verify_internal_token)):
    """
    语义缓存统计：条数/阈值/TTL，curl 验证用
    :param _:
    :return:
    """
    return cache_stats()

@app.delete("/internal/cache")
async def internal_cache_clear(_: None = Depends(verify_internal_token)):
    """
    语义缓存清除，curl 验证用
    :param _:
    :return:
    """
    return cache_clear()

@app.post("/internal/summary",response_model=assitantSummaryResponse)
async def internal_summary(
        req: assistantSummaryRequest,
        _: None = Depends(verify_internal_token)
):
    """
    Java的MQ消费者调用：把旧摘要+新增原文压成新摘要
    这里只管生成 水位线跟落库在Java侧 失败直接 503 让消费者放弃这次
    :param req: 旧摘要 + 新增原文
    :param _: 鉴权结果
    :return: 新摘要
    """
    try:
        print(f"[internal_summary] 收到请求 req={req}")
        text = await summarizeWindow(req.previousSummary, req.messages)
    except Exception as e:
        print(f"[memory] 摘要生成失败: {e}")
        raise HTTPException(status_code=503, detail="摘要生成失败")
    print(f"[internal_summary] 返回 type={type(text)}, summary_len={len(text)}")
    return assitantSummaryResponse(summary=text)

@app.post("/internal/profile",response_model=assistantProfileResponse)
async def profile(req: assistantProfileRequest,
                  _: None = Depends(verify_internal_token)):
    try:
        text = await buildProfile(req.previousProfile,req.summaries)
    except Exception as e:
        print(f"[memory] 画像生成失败: {e}")
        raise HTTPException(status_code=500, detail="画像生成失败")
    return assistantProfileResponse(profile=text)
