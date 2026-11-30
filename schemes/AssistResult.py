
from pydantic import BaseModel
from typing import Optional,List
class assistResult(BaseModel):
    title_draft: List[str]
    description_draft: str
    tags: List[str]
    style: str
    target_audience: str
    review_score: float
    is_pass: bool
    is_forced_pass: bool
    rule_engine_pass: bool
    rule_engine_msg: str
    retry_count: int
    # 核心文本 给Rag索引用
    core_text: str = ""
