"""
L0 规则路由：能用「固定规则 + 真实数据」回答的问题，不经过大模型。

为什么要有它：
- 每问一次“我有多少粉丝”都走一遍大模型，既慢又花钱，而且模型还可能把数字说错
- 这类问题的意图几乎不可能歧义，答案必须是准的 → 用规则直答

边界（很重要，不然会误伤）：
- 只认「短句」：超过 40 字的一律交给 agent（长句基本都是复杂问题）
- 只认三类：我的创作数据 / 站内热榜 / 明确编号的视频详情
- 命中之后仍然发 tool_start / tool_end 事件，所以前端的工具气泡和视频卡照常出现
"""
import re
from agents.tools.Videos import _make_detail_tool,_make_hot_tool,_make_my_stats_tool

# 长句不猜 宁可多花一次模型调用，也不要把用户的复杂问题当成“查粉丝数”
MAX_RULE_LEN = 30

def _fmt_stats(content: str,artifact: list) -> str:
    """数据类问题的收尾话术：数字原样、不加解读"""
    return content.strip() + "\n\n (数据来自实时统计,规则直答,仅供参考)"

def _fmt_hot(content: str,artifact: list) -> str:
    """热榜的收尾：给一句能直接用的建议,避免回答太干"""
    return content.strip() + "\n\n想蹭热度可以从这几条里挑角度,但别照抄文案一同题材同钩子容易被判重复."

def _fmt_detail(content: str,artifact: list) -> str:
    """视频详情：附一句怎么用这些数字"""
    return content.strip() + "\n\n播放涨得慢先看封面和前3秒,点赞率再改内容结构"

def match_rule(message: str,userId: int):
    """
    命中返回(工具对象,参数字典,文案函数),未命中返回None
    :param message: 用户这一条消息
    :param userId: 当前用户id
    :return: (工具, 参数, 文案函数)
    """
    text = (message or "").strip()
    if not text or len(text) > MAX_RULE_LEN:
        return None

    #1. 判断意图是否是创作数据
    if re.search(r"我的.{0.6}(播放|数据|点赞|评论|粉丝|作品|视频数)"
                 r"|我有多少粉丝|我多少粉丝|我发了多少", text):
        return (_make_my_stats_tool(userId),{}, _fmt_stats)

    #2. 站内热榜
    if re.search(r"热榜|热门|最火|排行榜|大家在?看", text):
        return (_make_hot_tool(userId), {"limit": 5}, _fmt_hot)

    #3. 明确编号/链接的视频详情（只认 /video/12 或「视频 12」这种写法）
    m = re.search(r"/video/(\d+)",text) or re.search(r"(?:视频|作品)\s*#?\s*(\d{1,9})", text)
    if m:
        return (_make_detail_tool(userId),{"video_id": int(m.group(1))},_fmt_detail)

    return None
