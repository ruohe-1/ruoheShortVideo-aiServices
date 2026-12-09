from typing import TypedDict, List, Dict, Optional
from pydantic import Field

# langgraph 全局状态字典
class assistState(TypedDict, total=False):
    #因为并非所有节点都需要往 state 里塞每个字段，不用每次都传全量也不会报类型校验问题（TypedDict 在运行时更多是“约定”，LangGraph 也能接受
    # 前置模块产出 】多模态预处理(抽帧+0CR+语音转字幕) >得到“视频核心文本”
    video_url: str
    raw_ocr_text: str # 原始OCR文本 多的时候不走vlm 少的时候走vlm
    vlm_desc: str # VLM描述
    video_core_text: str

    #总控产出
    keywords: List[str] #核心关键词
    style: str #风格基调
    target_audience: str #受众

    #规则引擎
    rule_engine_pass: bool #是否通过规则引擎
    rule_engine_msg: str # # 违规提示
    is_forced_pass: bool # 是否强制通过

    #标题产出
    title_draft: List[str] #5个候选标题的列表
    # 描述产出
    description_draft: str # 完整的视频描述文案
    tags: List[str] # 3-5个话题标签，不带#号
    # 评审
    review_score: float #评审分数
    is_pass: bool # 是否通过评审
    review_feedback: str #评审意见
    retry_target: str         # 打给谁：both/title/description

    #控制
    retry_count: int #重试次数
    max_retries: int # 最大重试次数
    need_retry: bool # 是否需要重试
    final: Optional[Dict]

    # 进度回传用
    task_id: str