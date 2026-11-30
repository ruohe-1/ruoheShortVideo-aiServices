import ahocorasick

_sensitive_automaton = None

SENSITIVE_WORDS = [
    "微信", "加V", "加v", "QQ", "二维码", "扫码",
    "赌博", "博彩", "代开发票", "办证",
    "国民党", "代孕"
]

def _load_sensitive_words():  # 加载敏感词
    global _sensitive_automaton
    if _sensitive_automaton is None:
        automaton = ahocorasick.Automaton()
        for idx, word in enumerate(SENSITIVE_WORDS):
            automaton.add_word(word, (idx, word))
        automaton.make_automaton()
        _sensitive_automaton = automaton
async def contains_sensitive(text: str) -> list:
    """
    检测文字中是否包含敏感词 返回命中的敏感词列表 空列表表示未命中
    """
    if not text:
        return []
    try:
        _load_sensitive_words()
        hits = []
        for end_idx, (word_idx, word) in _sensitive_automaton.iter(text):
            hits.append(word)
        return list(set(hits))
    except Exception as e:
        print("[WARN] 敏感词检测失败:", e)
        return []
