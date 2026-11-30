from pydantic import BaseModel
from typing import Optional,Literal

class chatResponse(BaseModel):
    action: Literal["chat","sign_in","review_video"] # 意图：普通对话/签到/审核视频
    reply: Optional[str] = ""