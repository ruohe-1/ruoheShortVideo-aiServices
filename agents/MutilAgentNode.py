import shutil
import tempfile

from langgraph.constants import END
from langgraph.graph import StateGraph

from method.SensitiveRules import contains_sensitive
from schemes.AssistState import assistState
import json
import os
from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from method.ContentExtractor import download_video, extract_ocr_text, extract_by_vlm_if_needed
from method.Progress import report_state
MAX_RETRIES = 2
model = init_chat_model(
    model="qwen4-max",
    model_provider="openai",
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    extra_body={"enable_thinking": False}
)
def _should_run(state, target: str) -> bool:
    # 第一次执行：两个 agent 都跑
    if state.get("retry_count", 0) == 0:
        return True
    # 重试：只有 retry_target 指定的 agent 跑
    return state.get("retry_target", "both") in ("both", target)

# 概括agent 用于生成视频核心内容的概括同时清洗脏数据
async def summarizer_node(state: assistState) -> dict:
    await report_state(state,60,"正在汇总核心内容")
    ocr_text = state.get("raw_ocr_text","") or ""
    vlm_desc = state.get("vlm_desc","") or ""
    merged = (ocr_text + "\n" + vlm_desc).strip()
    if not merged:
        # ocr+VLM都拿不到内容 直接用空字符串兜底
        return {"video_core_text": ""}
    prompt = f"""你是短视频内容总结专家。请把以下信息压缩成一段 "视频核心文本",用于后续生成标题、文案和标签。
[OCR 提取的画面文字]
{ocr_text}
[VLM补充的画面描述]
{vlm_desc}
要求：
1. 用客观、简练的中文概括，保留主题，核心事件、人物、场景、关键道具等
2. 去除广告水印、无意义数字、重复台词
3. 长度控制在25-200之间(太短信息不足，太长会干扰总控提炼关键词)
4. 不要编造视频中不存在的内容
请直接输出压缩后的视频核心文本：{{
    "video_core_text": "...“
}}
"""
    result = await model.ainvoke(prompt)
    content = result.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(content)
    return {"video_core_text": parsed["video_core_text"]}


#总控agent
async def orchestrator_node(state: assistState) -> dict:
    await report_state(state,66,"正在分析关键词,风格,受众")
    prompt = f"""根据以下视频核心内容，提取创作要素:
{state["video_core_text"]}

严格返回如下json格式：
{{
    "keywords": ["核心关键词1","核心关键词2","核心关键词3",...],
    "style": "悬念/干货/情绪/其他",
    "target_audience": "受众"

}}"""#{{是 JSON 格式 因为需要转义 否则会以为是插入变量
    # result = await model.ainvoke(
    #     {
    #         "messages": [
    #             {"role": "user","content": prompt}
    #         ]
    #     }
    # )
    result = await model.ainvoke(prompt)
    content = result.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(content) #将JSON格式的字符串转换为Python对象
    return {
        "keywords": parsed["keywords"],
        "style": parsed["style"],
        "target_audience": parsed["target_audience"]
    }

#标题agent
async def title_agent_node(state: assistState) -> dict:
    await report_state(state, 74, "正在生成候选标题与文案")
    if not _should_run(state, "title"):
        return {}  # 不调用 LLM，保留上一轮的 title_draft
    #强制注入关键词
    keywords_str = ",".join(state["keywords"])
    #如果存在评审意见 说明是重试 把意见塞进prompt
    feedback = ""
    if state.get("review_feedback") and state.get("retry_target") in ["both", "title"]:
        feedback = f"\n【上次评审未通过，请针对性修改】：{state['review_feedback']}"
    prompt = f"""你是爆款标题专家，请根据以下关键词和风格，生成5个吸引人的标题：
关键词：{keywords_str}
风格：{state["style"]}
{feedback}
[必须遵守的规则]
1. 字数限制：15-30 个字，绝不能超过 30 个字。
2. 必含词汇：必须包含以下关键词中的至少一个：{keywords_str}。
3. 风格要求：必须是{state["style"]}风格。
4. 绝对禁止：禁止包含敏感词，如暴力、色情、政治等。少使用夸大/诱导的词汇。
5. 格式要求：严格返回 JSON 格式：{{"titles": ["标题1", "标题2", "标题3", "标题4", "标题5"]}} 
""" #{{是 JSON 格式 因为需要转义 否则会以为是插入变量
    # result = await model.ainvoke({
    #     "messages": [
    #         {"role": "user","content": prompt}
    #     ]
    # })
    result = await model.ainvoke(prompt)
    content = result.content.strip()
    if content.startswith("```"):
        content = content.split("\n",1)[-1].rsplit("```",1)[0].strip()
    parsed = json.loads(content)
    return {"title_draft": parsed["titles"]}

#描述agent
async def description_agent_node(state: assistState) -> dict:
    await report_state(state,74,"正在生成候选标题与文案")
    if not _should_run(state, "description"):
        return {}  # 不调用 LLM，保留上一轮的 description_draft 和 tags
    keywords_str = ",".join(state["keywords"])
    feedback = ""
    if state.get("review_feedback") and state.get("retry_target") in ["both","description"]:
        feedback = f"\n【上次评审未通过，请针对性修改】：{state['review_feedback']}"
    prompt = f"""你是短视频文案专家，请生成视频描述和话题标签。
关键词： {keywords_str}
风格：{state["style"]}
{feedback}
[必须遵守的规则]
1. 描述字数：25-100个字。
2. 结构: 前一两句抓人眼球，中间带出核心亮点。
3. 标签：生成3-5个标签(不带#号)，需覆盖关键词。
4. 字符串内部如果需要引用，请使用中文书名号《》或中文引号「」，禁止使用英文双引号（"）。
   如需强调某词，写成：一句「通共」的指控。
5. 绝对禁止：禁止包含敏感词，如暴力、色情、政治等。少使用夸大/诱导的词汇。
6. 格式要求：严格要求返回json格式: {{"description": "描述内容","tags": ["标签1","标签2","标签3",...]}}
"""
    # result = await model.ainvoke({
    #     "messages": [
    #         {"role": "user","content": prompt}
    #     ]
    # })
    result = await model.ainvoke(prompt)
    content = result.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    parsed = json.loads(content)
    return {
        "description_draft": parsed["description"],
        "tags": parsed["tags"]
    }

#规则引擎agent
async def rule_engine_node(state: assistState) -> dict:
    await report_state(state,86,"正在进行合规校验")
    content = " ".join(state.get("title_draft",[]))
    content += " " + state.get("description_draft","")
    content += " "+" ".join(state.get("tags", []))
    hits = await contains_sensitive(content)
    if not hits: # 没有命中敏感词
        return {
            "rule_engine_pass": True,
            "rule_engine_msg": "",
            "is_forced_pass": False
        }
    msg = f"命中敏感词：{','.join(hits)}"
    if state.get("retry_count",0) >= MAX_RETRIES:
        return {
            "rule_engine_pass": True,
            "rule_engine_msg":  msg + "（重试达到上限，已强制放行，建议人工复核）",
            "is_forced_pass": True
        }
    return {
        "rule_engine_pass": False,
        "rule_engine_msg": msg,
        "review_feedback": msg,
        "retry_target": "both",
        "need_retry": True
    }

#评审agent
async def reviewer_node(state: assistState) -> dict:
    await report_state(state,88,"正在评审打分")
    prompt = f"""你的一名内容评审专家,请对以下内容打分(1-10):
标题: {state.get("title_draft","")}
描述： {state.get("description_draft","")}
标签： {state.get("tags",[])}
[评审维度]
1. 吸引力(能否吸引点击)
2. 准确性(是否跑题)
3. 合规性(是否有夸大、诱导、违规)
严格返回json格式:
{{
    "review_score": 8.5,
    "is_pass": true/false,
    "review_feedback": "指出具体问题,如果没有问题填空字符串",
    "retry_target": "both/title/description"
}}
如果分数大于等于7且没有问题,is_pass为true。
"""
    # result = await model.ainvoke({
    #     "messages": [
    #         {"role": "user","content": prompt}
    #     ]
    # })
    result = await model.ainvoke(prompt)
    content = result.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(content)
    score = float(parsed.get("review_score",0))
    passed = bool(parsed.get("is_pass", False) and score >= 7)
    target = parsed.get("retry_target", "both")
    if target not in  ("both", "title", "description"):
        target = "both"
    return {
        "review_score": score,
        "is_pass": passed,
        "review_feedback": parsed.get("review_feedback", ""),
        "retry_target": target,
        "need_retry": not passed,
    }


# 预处理节点
async def preprocess_node(state: assistState) -> dict:
    video_url = state.get("video_url","")

    # 抽帧进度回调写在节点内部：闭包能直接拿到 state，别再放模块顶层
    async def _frame(n, total):
        """
        抽帧 OCR 是这一段里最重的活，占 20~52 这 32 个百分点
        :param n: 当前帧序号
        :param total: 总帧数
        :return: 当前进度百分比(调java接口)
        """
        p = 20 + int(32 * n / max(total, 1))  # 计算当前进度百分比
        await report_state(state, min(p, 52), f"正在抽帧与识别画面文字 {n}/{total} 帧")  # 汇报进度

    if not video_url:
        return {"raw_ocr_text": "",
                "vlm_desc": ""}
    workdir = tempfile.mkdtemp(prefix="assist_pre_")
    try:
        await report_state(state,8,"正在下载视频") # 汇报进度
        # 下载oss视频
        local_path = await download_video(video_url,workdir)
        # 提取ocr文字
        await report_state(state,20,"正在抽帧与识别画面文字")
        ocr_text = await extract_ocr_text(local_path,workdir,on_frame=_frame)
        # 文本少使用VLM补充
        await report_state(state,55,"画面文字较少,正在理解画面")
        vlm_desc = await extract_by_vlm_if_needed(local_path,workdir,ocr_text)
        return {
            "raw_ocr_text": ocr_text,
            "vlm_desc": vlm_desc
        }
    except Exception as e:
        # 进挖坑表：这里以前只 print，异常被吞掉后流程照常“成功”，只是标题质量崩
        import traceback
        print("[preprocess_node] error:", repr(e))
        traceback.print_exc()
        return {"raw_ocr_text": "",
                "vlm_desc": ""}
    finally:
        pass
        # 但要是万一调试想留着看帧也行。先按生产思路清理
        # shutil.rmtree(workdir)

#最终输出节点
async def finalize_node(state:assistState) -> dict:
    await report_state(state,92,"正在整理输出")
    titles = state.get("title_draft", [])
    max_retries = state.get("max_retries", MAX_RETRIES)
    retry_count = state.get("retry_count",0)
    forced = state.get("is_forced_pass", False)
    if not state.get("is_pass",False) and retry_count >= max_retries: # 如果未通过且重试次数达到上限
        forced = True
    return {
        "final": {
            "title_draft": titles,
            "description_draft": state.get("description_draft",""),
            "tags": state.get("tags",[]),
            "style": state.get("style",""),
            "target_audience": state.get("target_audience",""),
            "review_score": state.get("review_score",0),
            "is_pass": state.get("is_pass",False),
            "is_forced_pass": forced,
            "rule_engine_pass": state.get("rule_engine_pass",False),
            "rule_engine_msg": state.get("rule_engine_msg",""),
            "retry_count": retry_count,
            "core_text": state.get("video_core_text","")
        }
    }


# 重试分发节点
async def dispatcher_node(state: assistState) -> dict:
    await report_state(state,70,"正在分发创作任务")
    # 只有失败节点把 need_retry 置 True 时才增加重试次数
    if state.get("need_retry"):
        return {
            "retry_count": state.get("retry_count", 0) + 1,
            "need_retry": False,
        }
    return {}

# 空节点 作用是整合各个节点的输出
async def join_node(state: assistState) -> dict:
    await report_state(state,82,"正在合并结果")
    # 纯汇合节点，不修改状态；等 title 和 desc 都执行完
    return {}

#把节点按照架构图连起来

#路由函数

def route_after_rule(state: assistState):
    """规则引擎路由：如果违规直接退回总控重试"""
    # if not state.get("rule_engine_pass",True): # 如果规则引擎未通过
    #     #如果重试超过2次 强制放行
    #     if state.get("retry_count", 0) >= MAX_RETRIES:
    #         return "force_pass"
    #     return "retry" # 重试
    # return "review" # 评审
    if state.get("is_forced_pass"):
        return "finalize"
    if state.get("rule_engine_pass"):
        return "review"
    if state.get("retry_count", 0) >= state.get("max_retries", MAX_RETRIES):
        return "finalize"
    return "retry"

def route_after_review(state: assistState):
    """评审路由：如果分数通过则返回最终结果，否则返回评审结果"""
    # score = state.get("review_score",0)
    # if score >= 7:
    #     return "pass"
    #
    # if state.get("retry_count",0) >= 2:
    #     return "force_pass" # 重试上限 强制放行
    #
    # return "retry" # 重试
    if state.get("is_pass"):
        return "finalize"
    if state.get("retry_count", 0) >= state.get("max_retries", MAX_RETRIES):
        return "finalize"
    return "retry"

def route_retry(state: assistState):
    """重试路由：如果重试次数超过2次则强制放行，否则返回重试结果"""
    target = state.get("retry_target","both")
    if target == "title":
        return "title"
    elif target == "description":
        return "desc"
    return "both"

#  构图
workflow = StateGraph(assistState)

#1. 添加节点
# 添加总结内容agent节点
workflow.add_node("preprocess",preprocess_node)
workflow.add_node("summarizer",summarizer_node)
workflow.add_node("orchestrator",orchestrator_node)
workflow.add_node("dispatcher", dispatcher_node)
workflow.add_node("title_agent",title_agent_node)
workflow.add_node("desc_agent",description_agent_node)
workflow.add_node("join", join_node)
workflow.add_node("rule_engine",rule_engine_node)
workflow.add_node("reviewer",reviewer_node)
workflow.add_node("finalize",finalize_node)
# #添加一个分发节点 用于实现并行生成与重试 (也可以用列表分发)
# workflow.add_node("dispatcher", lambda state: state)

#2. 添加边 预处理-> 总结 -> 总控-> 分发 -> 并行执行
workflow.set_entry_point("preprocess")
workflow.add_edge("preprocess", "summarizer")
workflow.add_edge("summarizer", "orchestrator")
workflow.add_edge("orchestrator", "dispatcher")
# 分发节点固定发两条 重试由agent自己判断是否跳过
workflow.add_edge("dispatcher", "title_agent")
workflow.add_edge("dispatcher", "desc_agent")
# 汇合后再进规则引擎 避免规则引擎跑两次
workflow.add_edge("title_agent", "join")
workflow.add_edge("desc_agent", "join")
workflow.add_edge("join", "rule_engine")
#3. 分发逻辑
# def dispatch_condition(state: assistState):
#     if state.get("retry_count"):
#         # return route_retry(state) # 重试
#         return {
#             "retry_count": state.get("retry_count", 0) + 1,
#             "need_retry": False,
#         }
#     return {}
# workflow.add_conditional_edges("dispatcher",
#                             dispatch_condition,
#                             {"title": "title_agent", "desc": "desc_agent", "both": ["title_agent", "desc_agent"]}
#                             )
#4. 并行结束 -> 规则引擎
# workflow.add_edge("title_agent","rule_engine")
# workflow.add_edge("desc_agent","rule_engine")
#5. 规则引擎->路由
workflow.add_conditional_edges("rule_engine",
                               route_after_rule,
                      {"review": "reviewer",
                                "retry": "dispatcher",
                                "finalize": "finalize"}
                               )
#6. 评审->路由
workflow.add_conditional_edges("reviewer",
                               route_after_review,
                      {"finalize": "finalize",
                                "retry": "dispatcher", }
                               )

#7. 结束
workflow.add_edge("finalize",END)

#8. 编译
# workflow.compile()
assist_graph = workflow.compile()   # 必须赋值，模块级只编译一次

