"""中文文本分块

不用langchain的RecursiveCharacterTextSplitter：
它是按字符数硬切,中文里经常一句话被劈成两半,召回质量下降
这里先按句末标点切句,再贪心拼到400字,块与块之间留60字重叠
重叠是为了防止"答案正好卡在两个块的交界处"

这里具体怎么选呢？
"""
import re

CHUNK_SIZE = 400 # 每块目标长度
OVERLAP = 60 # 相邻块重叠长度
MIN_LEN = 20 # 短于这个长度直接丢，避免"标题"这种碎片污染召回 todo 后续可做 把标题作为正文的前缀 或者用父子/元数据映射映射

# 在句末标点/换行之后切开 用lookbehind保留表点
_SENTENCE_RE = re.compile(r'([。！？\n])')

def _pack(sentences:list[str],chunk_size: int,overlap: int) -> list[str]:
    """
    把句子贪心装进块里 遇到单句超长先硬切 保证不会死循环
    :param sentences: 句子
    :param chunk_size: 切分大小
    :param overlap: 重叠长度
    :return: 切分好的块列表
    """
    chunks: list[str] = [] # 块列表
    buf = "" # 当前块

    for raw in sentences:
        s = raw.strip()
        if not s:
            continue

        # 单句本身超过块大小 先把buf吐出来 再对这句做硬切
        while len(s) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(s[:chunk_size])
            s = s[chunk_size - overlap:] #保留重叠部分 否则切得太生硬

        if len(buf) + len(s) <= chunk_size: # 当前块加上这句还不会超过块大小
            buf += s
        else:
            if buf:
                chunks.append(buf)
            # 新块以上一块的尾巴开头 上下文不断
            tail = buf[-overlap:] if buf else ""
            buf = tail + s
    if buf:
        chunks.append(buf)
    return chunks

def split_text(text: str,chunk_size: int = CHUNK_SIZE,overlap: int = OVERLAP) -> list[str]:
    """
    将原始文本切成若干块
    :param text: 原始文本
    :param chunk_size: 分块大小
    :param overlap: 重叠长度
    :return: 分块后的文本列表
    """
    text = (text or "").replace("\r\n","\n").strip() # 去除回车换行
    if not text:
        return []
    # 按句末标点切句
    sentences = [p for p in _SENTENCE_RE.split(text) if p.strip()]
    # 贪心装块
    chunks = [c for c in _pack(sentences,chunk_size,overlap)]
    # 过滤掉太短的块
    chunks = [c for c in chunks if len(c) > MIN_LEN]

    #整篇都很短，直接返回
    return chunks or [text[:chunk_size]]
