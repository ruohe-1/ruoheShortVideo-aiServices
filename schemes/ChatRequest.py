from pydantic import BaseModel,Field
from typing import Optional

class chatRequest(BaseModel):
    groupId : int #群聊ID
    userId : int #提问者ID
    message: str #提问内容
    # content: list[Optional[str]] = None #上下文
    content: list[str] = Field(default_factory=list)  # 默认空列表，不会是 None 否则后面调用的时候遍历none报错





