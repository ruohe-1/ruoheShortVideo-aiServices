
from pydantic import BaseModel
from typing import Optional
# 标题生成助手入参
class assistRequest(BaseModel):
    video_url: str
    video_core_text: Optional[str] = None # 前期测试可传，后期由预处理生成
    max_retries: int = 2
    task_id: Optional[str] = None # Java 侧的任务号，用于回传进度