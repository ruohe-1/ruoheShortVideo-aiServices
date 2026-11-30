from pydantic import BaseModel
from typing import Literal,Optional

class auditRequest(BaseModel):
    video_url: str
    title: str
    description: Optional[str] = ""
    duration: Optional[int] = None