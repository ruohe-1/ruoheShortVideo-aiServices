
from pydantic import BaseModel
from typing import Optional
class assistRequest(BaseModel):
    video_url: str
    video_core_text: Optional[str] = None # 前期测试可传，后期由预处理生成
    max_retries: int = 2