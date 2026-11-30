"""
RAG知识库的内部接口格式
只允许java网关调用 （/internal/** 靠 X-Internal-Token 鉴权），不对浏览器暴露
"""
from typing import Literal

from pydantic import BaseModel,Field

class knowledgeUpsertRequest(BaseModel):
    # 来源类型: video = 平台视频 doc = 人工文档
    # 用 Literal 而不是 str，Java 那边字段拼错了会直接 422，不会静默写进去。
    source: Literal["video","doc"]

    #视频id/文档id 统一转成字符串存payload
    # 这样 "12" 和 12 不会变成两条不同的来源。
    sourceId: str = Field(min_length=1,max_length=64)

    # 正文由 Java 拼好（标题 + 标签 + 描述 + core_text），Python 不认识业务表。
    # 5 万字上限只是防呆：正常一个视频的文案远到不了。
    content: str = Field(min_length=1, max_length=50000)

    title: str = Field(default="", max_length=500)
    videoId: int  | None = 0  # doc 来源填 0 #Optional[int] = Field(default=0)
    taskId: str | None = "" # 对应 assist_task.id，方便回溯
    authorName: str = Field(default="", max_length=200)

class knowledgeDeleteRequest(BaseModel):
    source: Literal["video","doc"]
    sourceId: str = Field(min_length=1,max_length=64)
