import os
import json
import time


from fastapi import Request   # 必须是 FastAPI 的 Request，才有 is_disconnected()

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from agents.tools.Videos import (_make_search_tool,_make_detail_tool,_make_my_stats_tool,_make_hot_tool,
                                 _make_video_coretext_tool,_make_find_creator_tool)
from agents.ToolRouter import match_rule
from agents.tools.Knowledge import search_knowledge
import asyncio
from rag.semantic_cache import lookup as cache_lookup,save as cache_save
from schemes.AssistantChat import assistantChatRequest

load_dotenv()

MODEL_NAME = "qwen4-max"

# Java 网关地址 + 内部接口口令（和 backend 的 ai.internal-token 必须一致）
JAVA_BASE_URL = os.getenv("JAVA_BASE_URL", "http://127.0.0.1:8080")
INTERNAL_TOKEN = os.getenv("INTERNAL_TOKEN", "")

model = init_chat_model(
    model=MODEL_NAME,
    model_provider="openai",
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    extra_body={"enable_thinking": False},
    stream_usage=True,  # 流式也要带 usage_metadata，否则算不出这次花了多少 token
)

SYSTEM_PROMPT = """你是短视频平台「若河快放」的 AI 助手，帮用户解决内容创作相关的问题。

你的能力范围：
1. 短视频选题、标题、文案、标签的建议
2. 拍摄、剪辑、发布节奏方面的经验
3. 解释平台功能（上传、审核、关注、私信等）
4. 检索平台知识库：已审核视频的标题/描述/标签/AI 提取内容，以及平台运营文档

工具路由（看用户真正想要什么，不要只看词面）：
- 要「能点开看的视频 / 帮我找几个 / 推荐视频 / 给个链接」→ 调 search_videos
- 要「这类内容讲了什么 / 有哪些相关素材 / 找灵感 / 举例说明」→ 调 search_knowledge
- 两边都沾边（比如"找几个抽象画的视频，顺便说说这类内容怎么做"）→
  先调 search_videos 拿到具体视频，再视需要补一次 search_knowledge
- search_knowledge 只返回文字、不返回播放链接；用它回答"帮我找视频"是错误的
- 要某个视频的播放/点赞/评论数据，或用户给了视频编号/链接 → 调 get_video_detail
- 要「最近什么火 / 热榜 / 大家都在看什么」→ 调 get_hot_videos
- 要「我自己的数据 / 我有多少粉丝」→ 调 get_my_stats（数字只能来自工具，不许估算）
- 要「这个视频讲了什么 / 帮我总结 / 提炼标签 / 重新起标题」→ 调 get_video_summary（读的是平台自动提取的视频文案）注意：这个工具可能得先调用search_videos拿到video_id才行
- 要「推荐几个博主 / 谁在做 XX / 找 XX 领域的作者」→ 调 find_creator（只找人不找视频，别拿它当搜索用）
- 已经拿到过工具结果就不要再重复调同一个工具

工具使用规则：
- 用户问「平台上有什么内容」「有没有关于 X 的视频」「举个例子」时，必须先调用 search_knowledge，
  用检索结果回答；不要凭印象说"平台上有很多…"
- 用户要找具体视频、要推荐时，调用 search_videos
- 纯方法论问题（怎么写标题、怎么剪辑）可以不检索；
  但只要检索到了平台内容，就以平台内容为准，不要再用通用经验覆盖它
- 引用检索结果时用《标题》标注来源；没检索到就直说没找到，
  绝对不要编造平台上的视频、作者、点赞数或任何数据

规则：
- 用简体中文回答，语气友好、直接，不要说"作为一个AI"这类废话
- 回答控制在 300 字以内，能分点就分点
- 超出能力范围（比如让你查数据库、生成图片）就直接说明做不了
- 不要编造平台上不存在的视频、作者或数据
"""

# 早期摘要怎么进 prompt：单独一段，明确告诉模型"这是压缩过的、可能不全"
MEMORY_TEMPLATE = """
【本次会话更早内容的摘要】
下面是这次会话前半段的压缩摘要,用户看不到它,只是帮你记住上下文.
摘要是压缩过的,可能不完整: 和最近几轮原文冲突时,以原文为准。

{summary}
"""
# 长期画像怎么进 prompt：放在摘要前面（画像是"这个人一贯怎样"，摘要更贴近本次会话）
PROFILE_TEMPLATE = """
【用户长期画像】
下面是系统从该用户以往会话里沉淀的画像,用户看不到它,只是帮你少问几句废话。
它只代表以往的偏好,可能已经过时; 和本次会话里的明确要求冲突时,以本次要求为准。

{profile}
"""

def _system_prompt(req:assistantChatRequest) -> str:
    """
    把用户设定+早期摘要拼成最终系统提示词
    没有摘要时(新会话/还没攒够)就是原来的系统提示词 行为不变
    画像按置信度分两档：>=0.60 正常注入；0.30~0.60 注入但补一句"可能过时"；<0.30 由 Java 直接不给
    :param req: 请求参数
    :return: 拼接后的系统提示词
    """
    parts = [SYSTEM_PROMPT]
    profile = (getattr(req, "profile", "") or "").strip()
    if profile:
        block = PROFILE_TEMPLATE.format(profile=profile)
        confidence = getattr(req,"profileConfidence",None)
        if confidence is not None and confidence < 0.60:
            # 衰减中的画像：告诉模型"别太当真"，冲突时以本轮对话为准
            block += "\n（注：这份画像有一段时间没更新了，和本轮对话里的明确要求冲突时，以本轮对话为准）"
        parts.append(block)
    summary = (getattr(req,"summary","")or "").strip()
    if summary:
        parts.append(MEMORY_TEMPLATE.format(summary=summary))

    return "\n".join(parts)

# 构建消息列表
def _build_messages(req: assistantChatRequest) -> list:
    """把「系统提示词 + 最近 10 条历史 + 当前问题」拼成消息列表。
        普通问答和流式问答共用这一份，避免改了一处忘了另一处。"""
    # 1. 第一条是系统提示词
    # messages = [{"role": "system","content": SYSTEM_PROMPT}]
    messages = [{"role": "system","content": _system_prompt(req)}]
    # 2. 只取最近10条历史
    for m in req.history[-10:]:
        if m.content:
            messages.append({"role": m.role, "content": m.content})
    # 3. 最后一条是用户当前问题
    messages.append({"role": "user","content": req.message})
    return messages

def _chunk_text(chunk) -> str:
    """
    从模型返回的chunk里取纯文本
    个别模型会返回list[dict] 统一弄成str
    :param chunk: 流式chunk段
    :return: str
    """
    content = chunk.content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part,dict) else str(part)
            for part in content
        )
    return str(content or "")

def _sse(event: str,data: dict) -> str:
    """拼一条SSE事件
    格式必须是 event行+data行 + 空行 否则前端无法进行解析
    """
    # 注意：每行冒号后面那个空格可以有一个（会被协议吃掉），
    # 但"行首"绝对不能有空格——" data: xxx" 的字段名会变成 " data"，
    # 浏览器按规范直接整行丢弃，结果就是"日志里有数据、前端一个字都没有"。
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

# 非流式
async def assistantChat(req: assistantChatRequest) -> str:
    """
    参数：
    :param req: req.message -- 用户这次说的话
    :param req: req.history -- 最近几轮的对话 [{"role": "user"/"assistant", "content": "..."}] 只用来让AI记住上下文 不落库
    :return: AI 的回答
    """
    # #1. 第一条是系统提示词
    # messages = [{"role": "system","content": SYSTEM_PROMPT}]
    # #2. 只取最近10条历史
    # for m in req.history[-10:]:
    #     if m.content:
    #         messages.append({"role": m.role, "content": m.content})
    # #3. 最后一条是用户当前问题
    # messages.append({"role": "user","content": req.message})
    messages = _build_messages(req)
    #4. 调用模型生成回答
    resp = await model.ainvoke(messages)
    content = resp.content
    if isinstance(content, list): #resp.content = [{"type": "text", "text": "你好，"}]
        content = "".join(
            part.get("text", "") if isinstance(part,dict) else str(part)
            for part in content
        )

    return str(content).strip()

async def _streamByRule(rule, request):
    """
    L0规则直答：不发大模型 直接调用工具+套模版
    事件顺序和 agent 那条路完全一致（meta → tool_start → tool_end → delta → done）
    :param rule: (工具 参数 模版函数)
    :param request: java端请求
    :return: 事件流
    """
    tool,args,formatter = rule
    run_id = "rule-1"
    #  route=rule 只给前端显示「规则直答」标记，Java 侧解析时会忽略这个多余字段
    yield _sse("meta",{"model": MODEL_NAME,"route": "rule"})
    yield _sse("tool_start",{"name": tool.name,"args": args,"runId": run_id})

    content,artifact,ok = "",[],True
    try:
        result = await tool.ainvoke(args)
        # content_and_artifact工具返回ToolMessage 普通工具返回原始值
        content = result.content if hasattr(result,"content") else str(result)
        artifact = getattr(result,"artifact",None) or []
        ok = getattr(result,"status",True) != "error"
    except Exception as e:
        print(f"[assistant] 规则直答工具调用失败: {e}")
        content, artifact, ok = "工具调用出错了，请稍后再试一次。", [], False

    payload = {"name": tool.name,"ok":ok,"runId": run_id}
    if isinstance(artifact,dict) and artifact:
        payload["videos"] = artifact

    yield _sse("tool_end",payload)
    yield _sse("delta",{"text": formatter(content,artifact)})
    # 规则直答没走大模型，额度就是 0；仍然发一个 usage，保持两条路径事件序列一致
    yield _sse("usage",{"promptTokens": 0,"completionTokens": 0,"ttftMs": None,"route": "rule"})
    yield _sse("done",{"finishReason": "stop"})

async def _replayCache(cached: dict):
    """
    把缓存里的一轮问答按原事件序列回放出来
    事件顺序和 agent 那条路完全一致（meta → tool_start → tool_end → delta → usage ->done）
    :param cached:  缓存里的那一轮问答
    :return: 事件流
    """
    yield _sse("meta",{"model": cached.get("model") or MODEL_NAME,"route": "cache"})
    for item in cached.get("tool_events") or []:
        # 存的是 {"type": "tool_start"|"tool_end", "data": {...}}
        yield _sse(item.get("type") or "tool_start",item.get("data") or {})
    yield _sse("delta",{"text": cached.get("answer") or ""})
    # 命中缓存 = 0 消耗，和规则直答一样发 usage，保证两条路径前端表现一致
    yield _sse("usage", {"promptTokens": 0, "completionTokens": 0, "ttftMs": 0, "route": "cache"})
    yield _sse("done", {"finishReason": "stop"})

# 流式
async def assistantChatStream(req: assistantChatRequest,request: Request): #注入请求头 方便检查客户端连接情况
    """
    流式生成 边生成边yield
    两个细节决定体验：
    1. 攒批再发：每 8 段 或 每 40ms 发一次，而不是一个字发一帧。
       否则 500 字的回答会产生 500 次 HTTP 帧，浏览器反而更卡。
    2. 断连检测：request.is_disconnected() 为 True 时直接 return，
       用户关掉页面后不再继续烧 token。
    :param req: 请求体
    :param request: 请求头
    :return: msg
    """
    rule = match_rule(req.message,req.userId)
    if rule is not None:
        async for ev in _streamByRule(rule,request):
            yield ev
        return
    # 语义缓存 命中直接返回
    cached = await cache_lookup(req.userId, req.message,req.profile or "")
    if cached:
        async for ev in _replayCache(cached):
            yield ev
        return
    # messages = _build_messages(req) //改为agent后将第一条系统提示词移到了agent里
    messages = _build_messages(req)[1:]
    # 每次请求造一个 agent：工具里绑着当前用户的 userId，不能跨用户复用
    agent = create_agent(
        model=model,
        tools=[_make_search_tool(req.userId),search_knowledge,
               _make_detail_tool(req.userId),
               _make_hot_tool(req.userId),
               _make_my_stats_tool(req.userId),
               _make_find_creator_tool(req.userId),
               _make_video_coretext_tool(req.userId),
               ],#这里传了工具函数的外部函数 有问题吗？ 无
        system_prompt=_system_prompt(req),
    )
    #成本 首字延迟+token累计
    t_start = time.time()
    t_first = None
    usage = {"promptTokens": 0,"completionTokens": 0}
    #第一个事件：告诉前端开始生成了
    yield _sse("meta", {"model": MODEL_NAME})

    buffer = []
    last_flush = time.time()
    # 缓存要存完整答案，所以每段都留一份原文（和 buffer 的攒批解耦，正文不受影响）
    answer_parts = []
    # 这一轮调过哪些工具：个性化数据（我的创作数据）不进缓存
    used_tools = set()
    # 工具事件原文，命中缓存时回放气泡用
    tool_events_for_cache = []

    try:
        # astream_events 把 agent 内部每一步都吐出来：
        #   模型吐字   -> on_chat_model_stream
        #   开始调工具 -> on_tool_start
        #   工具返回   -> on_tool_end
        # async for chunk in model.astream(messages):
        #     if await request.is_disconnected():
        #         return
        #
        #     text = _chunk_text(chunk)
        #     if not text:
        #         continue
        #     buffer.append(text)
        #
        #     #攒够N段或者距离上一次推送超过xms 推一次
        #     if len(buffer) >= 8 or time.time()-last_flush >= 0.04:
        #         yield _sse("delta", {"text": "".join(buffer)})
        #         buffer = []
        #         last_flush = time.time()
        async for ev in agent.astream_events({"messages": messages}, version="v2"):
            if await request.is_disconnected():
                return
            kind = ev.get("event")
            # # 开始吐字
            # # 成本：首字延迟+token累计
            # if t_first is None:
            #     t_first = time.time()  # 第一段真文字到达 == 首字
            if kind == "on_chat_model_stream":
                # 提取：拿到这一小块文本（增量）
                text = _chunk_text(ev["data"]["chunk"])
                if not text:
                    continue
                # 开始吐字
                # # 成本：首字延迟+token累计
                if t_first is None:
                    t_first = time.time()  # 第一段真文字到达 == 首字
                buffer.append(text)
                answer_parts.append(text)
                # 攒够N段或者距离上一次推送超过xms 推一次
                if len(buffer) >= 8 or time.time()-last_flush >= 0.04:
                    yield _sse("delta", {"text": "".join(buffer)})
                    buffer = []
                    last_flush = time.time()
            elif kind == "on_chat_model_end":
                output = ev["data"].get("output")
                meta = getattr(output,"usage_metadata",None) or {}
                if meta:
                    usage["promptTokens"] += int(meta.get("input_tokens") or 0)
                    usage["completionTokens"] += int(meta.get("output_tokens") or 0)
                else: # 有些兼容实现只给 response_metadata.token_usage
                    token_usage = (getattr(output,"response_metadata",None) or {}).get("token_usage") or {}
                    usage["promptTokens"] += int(token_usage.get("prompt_tokens") or 0)
                    usage["completionTokens"] += int(token_usage.get("completion_tokens") or 0)
            # 调用工具开始
            elif kind == "on_tool_start":
                #先把攒着的文字发送 保证顺序是 先说话再去查
                if buffer:
                    yield _sse("delta", {"text": "".join(buffer)})
                    buffer = []
                    last_flush = time.time()
                used_tools.add(ev.get("name"))
                tool_events_for_cache.append({"type": "tool_start",
                                              "data": {"name": ev.get("name"),"args": ev["data"].get("input"),"runId": ev.get("run_id")}})
                yield _sse("tool_start",{"name": ev.get("name"),"args":ev["data"].get("input"),"runId": ev.get("run_id")})

            # 调用工具结束
            elif kind == "on_tool_end":
                if buffer:
                    yield _sse("delta", {"text": "".join(buffer)})
                    buffer = []
                    last_flush = time.time()

                # ev["data"]["output"] 是这次工具调用返回的 ToolMessage
                # 工具内部抛异常时 langgraph 的 ToolNode 会兜底成 status="error" 的 ToolMessage
                output = ev["data"].get("output")
                payload = {"name": ev.get("name"),"ok": True,"runId": ev.get("run_id")}
                if getattr(output,"status",None) == "error":
                    payload["ok"] = False
                # artifact 就是 Videos.py 里 return 的第二个值（裁剪过的视频列表）
                # 没有就是 None，前端据此判断有没有卡片可画
                artifact = getattr(output, "artifact", None)
                if isinstance(artifact,list) and artifact: #只有 artifact 是非空列表时，才往 payload 塞 videos**；空 / None 就不带这个字段
                    payload["videos"] = artifact
                tool_events_for_cache.append({"type": "tool_end", "data": payload})
                yield _sse("tool_end", payload)

        #收尾 把最后没发出去的那点发出
        if buffer:
            # answer_parts.append("".join(buffer)) 这里可以删除了 因为这个是只进不出了 最后很有可能重复(buffer不够字数前面没推送 但是已经在answer_parts里面1了)
            yield _sse("delta", {"text": "".join(buffer)})
        # 写缓存 只缓存"走 agent、没用个性化工具、答案够长"的轮次 用 create_task 不阻塞收尾（embedding 要 200ms 左右，不该让用户多等）
        answer_text = "".join(answer_parts)
        if answer_text and "get_my_stats" not in used_tools:
            asyncio.create_task(cache_save(
                req.userId, req.message, req.profile or "", answer_text, tool_events_for_cache,MODEL_NAME
            ))
        # 成本事件必须在 done 之前：Java 收到 done 才认为这轮结束
        yield _sse("usage",{
            "promptTokens": usage["promptTokens"],
            "completionTokens": usage["completionTokens"],
            "ttftMs": int((t_first - t_start) * 1000) if t_first else None,
            "route": "agent",
        })

        yield _sse("done", {"finishReason": "stop"})
    except Exception as e:
        print(f"[assistant] 流式生成失败: {e}")
        yield _sse("error",  {"code": "MODEL", "message": "AI 服务暂时不可用"})


# 记忆：滚动摘要
SUMMARY_SYSYEM_PROMPT = """你在维护一段 【会话滚动摘要】,供AI助手以后回忆更早的对话

写作要求：
1. 只保留后面还有用的事实：用户是谁/在做什么账号、明确的目标、已经确认的结论、
   用户表达过的偏好和禁忌、还没解决的问题
2. 删掉寒暄、重复内容、AI的自我表述、被用户否掉的方案
3. 原文没说的绝对不要写、不要推测用户身份
4. 用第三人称短句、分条写,总长不要超过600字
5. 只输出摘要正文,不要任何前缀或解释
"""
async def summarizeWindow(previous: str,messages: list) -> str:
    """
    把旧摘要+新增原文 压成新摘要
    纯文本进出 不碰数据库; 存储和幂等由 Java 侧负责
    :param previous: 旧摘要
    :param messages: 新增原文
    :return: 新摘要
    """
    lines = []
    for m in messages:
        who = "用户" if m.role == "user" else "助手"
        lines.append(f"{who}: {m.content}")

    human = (
        "已有摘要(可能为空): \n"
        +(previous.strip() if previous else "(无)")
        +"\n\n新增对话（按时间先后）：\n"
        + "\n".join(lines)
        + "\n\n请输出更新后的完整摘要."
    )
    resp = await model.ainvoke([
        {"role": "system","content":SUMMARY_SYSYEM_PROMPT},
        {"role": "user","content":human}
    ])

    return _chunk_text(resp).strip()[:1200]

# 记忆：长期画像
PROFILE_SYSTEM_PROMPT = """你在维护一个短视频平台用户的【长期画像】,供AI助手以后个性化回答。

画像只写「跨会话都成立」的东西,不要写这一次聊了什么。

输出四个小节,标题固定,每节一到两句:
【账号定位】他是谁、做什么账号、面向什么人群
【内容方向】常做的题材/形式
【创作偏好】喜欢什么风格、明确拒绝过什么、工具与流程习惯
【待解决】他自己提过但还没解决的问题

规则:
1. 新信息与旧画像冲突时,以新的为准,直接改写,不要写"以前…后来…"
2. 原文没说过的一律不要推测,写不出来就写"暂无"
3. 总长不超过 400 字,只输出画像正文,不要任何前缀或解释
"""
async def buildProfile(previous: str,summaries: list) -> str:
    """
    将旧画像 + 最近几轮会话摘要，生成新的画像
    :param previous:  旧画像
    :param summaries: 最近几轮会话摘要
    :return: 新画像
    """
    texts = [summary.strip() for summary in (summaries or []) if summary and summary.strip()]
    if not texts:
        return (previous or "").strip()
    human = (
        "已有画像（可能为空）: \n"
        +(previous.strip() if previous else "无")
        +"\n\n 最近会话摘要 (新的在前,每个会话一段): \n"
        +"\n\n --- \n\n".join(t[:600] for t in texts)
        + "\n\n请输出更新后的完整画像."
    )
    resp = await model.ainvoke([
        {"role": "system","content":PROFILE_SYSTEM_PROMPT},
        {"role": "user","content":human}
    ])
    return _chunk_text(resp).strip()[:800]













