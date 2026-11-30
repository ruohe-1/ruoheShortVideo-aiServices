#助手对话的请求/响应格式
from pydantic import BaseModel,Field
from typing import List,Literal

class assistantMessage(BaseModel):
        # 只允许 user / assistant 两种角色
        # 故意不开放 "system"：否则前端可以自己塞系统提示词，把 AI 带偏
    role: Literal["user", "assistant"]
    content: str

# 助手请求格式
class assistantChatRequest(BaseModel):
    userId: int                  # 用户ID 后端填
    message: str                # 用户这次说的话
    history: List[assistantMessage] = Field(default_factory=list) #最近几轮的对话
    # 更早内容的滚动摘要：java从ai_conversation_summary 读出来带过来的数据
    summary: str = ""
    # 长期画像：java从 ai_user_profile 读出来带过来的（跨会话，代表以往偏好）
    profile: str = ""
    # 画像置信度（0.20~1.00）：Java 侧已经按 <0.30 过滤过一次，这里只管"略旧"时的措辞
    profileConfidence: float | None = None

# 助手响应格式
class assistantChatResponse(BaseModel):
    reply: str # AI 的回答

# 记忆 滚动摘要
class assistantSummaryRequest(BaseModel):
    previousSummary: str = "" # 滚动摘要
    messages: List[assistantMessage] = Field(default_factory=list)

class assitantSummaryResponse(BaseModel):
    summary: str  # 更新后的摘要

#记忆 长期画像
class assistantProfileRequest(BaseModel):
    previousProfile: str = ""
    summaries: List[str] = Field(default_factory=list)

class assistantProfileResponse(BaseModel):
    profile: str  # 更新后的画像
