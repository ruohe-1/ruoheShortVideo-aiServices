
from pydantic import BaseModel
from typing import Literal,Optional

class auditResult(BaseModel):
    verdict: Literal["pass", "review", "block"] #pass=通过 review=存疑 block=违规
    category: Literal["涉政", "涉黄", "广告", "其他","无"] #违规类型：涉政/涉黄/广告/其他/无
    reason: str  #模型给出的理由
    raw_content: Optional[str] = None