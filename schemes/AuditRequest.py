from pydantic import BaseModel
from typing import Literal, Optional, List


class auditRequest(BaseModel):
    video_url: str
    title: str
    description: Optional[str] = ""
    duration: Optional[int] = None
    images: Optional[List[str]] =  []       # 图文：图片 URL 列表；非空就走图文分支