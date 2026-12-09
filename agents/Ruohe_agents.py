#import json
import os

from method.ImageAudit import image_audit
import shutil,tempfile
from method.ContentExtractor import download_video
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from schemes.AuditResult import auditResult
from schemes.AuditRequest import auditRequest
from schemes.ChatRequest import chatRequest
from schemes.ChatResponse import chatResponse
from method.QuickFilter import quick_filter
from method.VlmAudit import vlm_audit

load_dotenv()
#1. 初始化模型
model = init_chat_model(
    model="qwen4-max",
    model_provider="openai",
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    extra_body={"enable_thinking": False}
)
#2. 创建审核提示词
system_message_prompt_template = """
你是一个短视频内容审核助手。请审核视频的标题和描述，判断是否违规。
你可以适当放宽一些 因为有一些科普或者教育类型的视频是需要涉及这些方面的
违规类型限定为：涉政、涉黄、广告、其他。
请只返回 JSON，严格如下格式：
{"verdict":"pass","category":"无","reason":"内容正常"}
（verdict 三个取值 pass/review/block，category 五个取值 涉政/涉黄/广告/其他/无）
"""
#2.1 创建聊天提示词
chat_prompt = """
你是短视频平台群聊里的AI助手。用户会@你提问或闲聊。
上下文格式为"昵称:消息"，最近的排在最后。
若用户提到"签到"，返回 {"action":"sign_in","reply":""}；
其他情况正常聊天，返回 {"action":"chat","reply":"你的回答"}
只返回 JSON
"""
#3. 创建agent 这里可以绑定自定义的模型和提示词
agent = create_agent(
    model=model,
    system_prompt=system_message_prompt_template,
    response_format=auditResult
)
#3.1 创建chatAgent
chat_agent_ruo = create_agent(
    model=model,
    system_prompt=chat_prompt,
    response_format=chatResponse
)
#4. invoke调用
# async def chat(audit: auditRequest) -> auditResult:
#     try:
#         result = await agent.ainvoke({
#         "messages": [
#             {"role": "user","content": f"标题: {audit.title}\n描述: {audit.description}"}
#         ]
#         })
#         structured: auditResult = result["structured_response"]
#         raw_content = result["messages"][-1].content
#         if isinstance(raw_content, list):
#             raw_content = json.dumps(raw_content, ensure_ascii=False)
#         structured.raw_content = raw_content
#         return structured
#     except Exception as e:
#         print(e)
#         return auditResult(
#             verdict="review",
#             category="其他",
#             reason=f"模型调用异常:{e}"
#         )
async def chat(audit: auditRequest) -> auditResult:
    try:
        # 图文： 按图片审核（不抽帧）
        if audit.images:
            return  await image_audit(audit.images, audit.title, audit.description or "")
        # 视频： 这边先做下到本地，quick_filter 与 vlm_audit 复用同一个文件
        # 原来是各自拿着 OSS URL 让 ffmpeg 做网络跳读，7 分钟的视频要跳两遍，既是超时的主因，也白白多花一倍带宽
        # 1. 快速过滤（抽5帧：NSFW + OCR敏感词）
        # qf = await quick_filter(audit.video_url , audit.duration or 0)
        # if qf.verdict == "block":
        #     return auditResult(verdict=qf.verdict, category=qf.category,
        #                        reason=qf.reason, raw_content=str(qf.raw_content))
        #
        # # 2. VLM 精细审核（抽5帧）
        # vr = await vlm_audit(audit.video_url, audit.title,
        #                      audit.description or "", audit.duration or 0)
        workdir = tempfile.mkdtemp(prefix="audit_")
        try:
            local = await download_video(audit.video_url,workdir)
            qf = await quick_filter(local, audit.duration or 0)
            if qf.verdict == "block":
                return auditResult(verdict=qf.verdict, category=qf.category,
                                   reason=qf.reason, raw_content=str(qf.raw_content))

            vr = await vlm_audit(local,audit.title, audit.description or "", audit.duration or 0)
            return auditResult(verdict=vr.verdict, category=vr.category,
                               reason=vr.reason, raw_content=str(vr.raw_content))
        finally:
            shutil.rmtree(workdir)
    except Exception as e:
        print(e)
        return auditResult(verdict="review", category="其他", reason=f"审核异常:{e}")

#4.1 invoke调用
async def chatAgent(message: chatRequest) -> chatResponse:
    try:
        history = "\n".join( x for x in message.content if x)
        result = await chat_agent_ruo.ainvoke({
        "messages": [
            {"role": "user","content": f"{history}\n当前用户ID:{message.userId}\n问题：{message.message}"}
        ]
        })
        structured: chatResponse = result["structured_response"]
        return structured
    except Exception as e:
        print(e)
        return chatResponse(
            action="chat",
            reply=f"模型调用异常:{e}"
        )