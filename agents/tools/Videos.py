import httpx
from langchain_core.tools import tool
from dotenv import load_dotenv
load_dotenv()
import os


JAVA_BASE_URL = os.getenv("JAVA_BASE_URL")
INTERNAL_TOKEN = os.getenv("INTERNAL_TOKEN")

# 前端卡片只用这 6 个字段。playUrl / createdTime / isLiked 不用塞进 SSE：
# 卡片点进去就是详情页，播放地址到那边再取，SSE 单行也能短一半。
CARD_FIELDS = ("videoId", "title", "coverUrl", "nickName", "likeCount", "duration")

def _to_card(v: dict) -> dict:
    """
    把 Java 的 VideoSearchVO 裁成前端卡片要的字段
    :param v: Java 的 VideoSearchVO
    :return: 前端卡片要的字段
    """
    return {k: v.get(k) for k in CARD_FIELDS}

async def _post_java(path: str,payload: dict) -> dict:
    """
    统一的内部接口调用：header在这个地方拼 以后换地址/加签名都改这里
    :param path: 路径
    :param payload: 请求体
    :return: 响应头
    """
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{JAVA_BASE_URL}{path}",
            headers={"X-Internal-Token": INTERNAL_TOKEN},
            json=payload
        )
        return resp.json()

def _card_lines(videos: list) -> list:
    """
    热榜/详情共用的文本行：格式和 search_videos 保持一致，模型才不会写乱
    :param videos: 视频列表
    :return: 文本行
    """
    lines = []
    for i,v in enumerate(videos,1):
        lines.append(
            f"{i}. <<{v.get('title')}>>"
            f" | 作者：{v.get('nickName') or '未知'}"
            f" | 点赞：{v.get('likeCount') or 0}"
            f" | 链接：/video/{v.get('videoId')}"
        )
    return lines

def _make_search_tool(userId: int):
    """造一个已经绑定当前用户的"搜索站内视频工具"
    userId 已经确定 不暴露在函数签名里
    """
    # response_format="content_and_artifact"：返回值拆成两份
    #   content  → 给模型看的文本，进上下文，模型据此回答
    #   artifact → 原始结构化列表，模型看不到，只挂在 ToolMessage 上给程序用
    # 好处：卡片数据不占模型上下文，模型也没机会编造出一张卡片
    @tool(response_format="content_and_artifact")
    async def search_videos(keyword: str,limit: int = 5):
        """
        按关键词搜索本平台(若河快放)上的真实视频
        什么时候用：
        1. 用户想找视频、要推荐、问"有没有...的视频"等
        2. 用户问「有没有…的视频」「帮我找几个…」
        什么时候不用：
        1. 用户问怎么写标题、怎么剪辑这类纯经验问题不调用
        2. 用户问的是「这类内容讲了什么 / 有什么素材 / 找灵感」→ 用 search_knowledge
        注意：本工具返回的是可播放的视频列表；search_knowledge 只返回文字，没有链接。
        :param keyword: 搜索关键词 只填主题词或事物名
        :param limit: 最多返回几条 默认5 最多10
        :return: (给模型看的文本, 给前端卡片用的列表)
        """
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{JAVA_BASE_URL}/internal/tool/searchVideos",
                    headers={"X-Internal-Token": INTERNAL_TOKEN},
                    json={"keyword": keyword,"limit": limit,"userId": userId}
                )
                body = resp.json() #解析为字典
        except Exception as e:
            print(f"[assistant] 搜索工具调用失败: {e}")
            # 工具失败不要往外抛：抛出去整个 agent 就断了。
            # 返回一句提示，让模型自己决定怎么跟用户解释。
            return ("站内搜索服务暂时不可用，请直接用你已有的知识回答，并说明这次没能检索站内视频。",  [])

        if body.get("code") != 200:
            return  (f"站内搜索失败: {body.get('msg')}", [])

        videos = body.get("data") or [] # 获取搜索结果列表，如果没有则返回空列表
        if not videos:
            return (f"站内没有搜索到和「{keyword}」相关的视频。", [])

        lines = [f"站内共找到{len(videos)} 个和「{keyword}」相关的视频："]

        for i,v in enumerate(videos,1):
            lines.append(
                f"{i}. <<{v.get('title')}>>"
                f" | 作者：{v.get('nickName') or '未知'}"
                f" | 点赞：{v.get('likeCount') or 0}"
                f" | 链接：/video/{v.get('videoId')}"
            )
        lines.append("回答时请直接引用上面的真实标题，不要编造平台上不存在的视频。")
        # 第一个返回值：模型看到的文本（和以前一字不差）
        # 第二个返回值：artifact，AssistantAgent 会把它塞进 tool_end 的 data.videos
        return ("\n".join(lines), [_to_card(v) for v in videos])
    return search_videos

# 获取视频详情工具
def _make_detail_tool(userId: int):
    """
    单个视频的真实数据： 播放/点赞/评论/分享 + 作者/时长
    :param userId:
    :return: Tool
    """
    @tool(response_format="content_and_artifact")
    async def get_video_detail(video_id: int):
        """
        查某个具体视频的真实数据（播放量、点赞、评论、分享、作者、时长）
        什么时候用：
        1. 用户给出视频编号或链接，问“这个视频数据怎么样”
        2. 用户问“我刚发的那条怎么样”，从上下文里拿到编号后调用
        什么时候不用：用户只是让你找视频/推荐 → 用 search_videos
        :param video_id: 视频编号，就是链接 /video/ 后面那串数字
        :return: (给模型看的文本, 给前端卡片用的列表)
        """
        try:
            body = await _post_java("/internal/tool/getVideoDetail",
                                {"videoId": video_id,"userId": userId})
        except Exception as e:
            print(f"[assistant] 获取视频详情工具调用失败: {e}")
            return ("视频详情服务暂时不可用，这次先不要给用户报具体数字。", [])

        if body.get("code") != 200:
            return (f"没有查到视频 #{video_id} 的数据：{body.get('msg')}", [])

        v = body.get("data") or {}
        if not v:
            return  (f"没有查到视频 #{video_id} 的数据。", [])

        text = (
            f"视频 <<{v.get('title')}>>（#{v.get('videoId')}）\n"
            f"作者：{v.get('nickName') or '未知'}｜时长：{v.get('duration') or 0} 秒\n"
            f"播放：{v.get('playCount') or 0}｜点赞：{v.get('likeCount') or 0}"
            f"｜评论：{v.get('commentCount') or 0}｜分享：{v.get('shareCount') or 0}\n"
            f"链接：/video/{v.get('videoId')}"
        )
        return (text, [_to_card(v)])
    return get_video_detail

# 站内热搜榜工具
def _make_hot_tool(userId: int):
    """
    站内热搜榜
    :param userId: java端透传 这边做闭包
    :return: Tool
    """
    @tool(response_format="content_and_artifact")
    async def get_hot_videos(limit: int = 5):
        """
        查站内当前热度榜(按真实热度分排序的、已过审的视频)
        :param limit: 最多返回几条 默认5 最多10
        :return: (给模型看的文本, 给前端卡片用的列表)
        """
        try:
            body = await _post_java("/internal/tool/getHotVideos",
                                    {"limit": limit,"userId": userId})
        except Exception as e:
            print(f"[assistant] 热搜榜工具调用失败: {e}")
            return ("热榜服务暂时不可用，不要凭印象编造热门视频。", [])

        if body.get("code") != 200:
            return (f"热榜服务调用失败: {body.get('msg')}", [])

        videos = body.get("data") or []
        if not videos:
            return ("站内热榜暂时是空的（可能刚清过热度缓存）。", [])

        lines = [f"站内当前热度前 {len(videos)} 的视频："] + _card_lines(videos)
        lines.append("回答时请直接引用上面的真实标题，不要编造平台上不存在的视频。")
        # 第一个返回值：模型看到的文本（和以前一字不差）
        # 第二个返回值：artifact，AssistantAgent 会把它塞进 tool_end 的 data.videos
        return ("\n".join(lines), [_to_card(v) for v in videos])
    return get_hot_videos

# 获取个人创作者数据工具
def _make_my_stats_tool(userId: int):
    """
    我的创作数据（只统计已过审作品）
    :param userId: java端透传 这边做闭包
    :return: Tool
    """
    @tool(response_format="content_and_artifact")
    async def get_my_stats():
        """
        查当前用户自己的创作数据总览：作品数、总播放、总点赞、总评论、粉丝数
        什么时候用：用户问“我数据怎么样 / 我有多少播放 / 我多少粉丝”
        什么时候不用：用户问的是别人的数据、或站内热榜 → 用 get_hot_videos
        注意：数字必须来自本工具，绝对不要估算或编造
        :return: (给模型看的文本, 空列表)
        """
        try:
            body = await _post_java("/internal/tool/getMyStats",
                                    {"userId":userId})
        except Exception as e:
            print(f"[assistant] 获取个人创作者数据工具调用失败: {e}")
            return ("个人创作者数据服务暂时不可用，不要凭印象编造数据。", [])

        if body.get("code") != 200:
            return (f"个人创作者数据服务调用失败: {body.get('msg')}", [])

        s = body.get("data") or {}
        text = (
            "你的创作数据（只统计已过审的视频）：\n"
            f"- 作品数：{s.get('videoCount') or 0}\n"
            f"- 总播放：{s.get('totalPlayCount') or 0}\n"
            f"- 总点赞：{s.get('totalLikeCount') or 0}\n"
            f"- 总评论：{s.get('totalCommentCount') or 0}\n"
            f"- 粉丝数：{s.get('followerCount') or 0}"
        )
        return (text,[])
    return get_my_stats

# AI工具 获取视频核心摘要
def _make_video_coretext_tool(userId: int):
    """
    读某个视频的完整文案（平台用 OCR + 视觉模型从画面和口播里提取的文字）
    :param userId: java端透传 这边做闭包
    :return: Tool
    """
    @tool(response_format="content_and_artifact")
    async def get_video_coretext(video_id: int):
        """
        读某个视频的完整文案（平台用 OCR + 视觉模型从画面和口播里提取的文字） 注意可能得先根据关键词搜索找到视频编号video_id
        什么时候用：
        1. 用户问「这个视频讲了什么 / 帮我总结一下 / 提炼标签 / 重新起个标题」
        2. 用户给了视频编号或链接，想基于内容而不是数据做二次创作
        什么时候不用：
        1. 只要播放、点赞这类数字 → 用 get_video_detail
        2. 只是找视频 → 用 search_videos
        注意：文案是机器识别的，可能有错别字；只依据它回答，读不到就说读不到。
        :param video_id: 视频编号，就是链接 /video/ 后面那串数字
        :return: (给模型看的文本, 给前端卡片用的列表)
        """
        try:
            body = await _post_java("/internal/tool/getVideoSummary",
                                    {"videoId": video_id,"userId": userId})
        except Exception as e:
            print(f"[assistant] 获取视频核心摘要工具调用失败: {e}")
            return ("读文案的服务暂时不可用，这次不要凭空总结视频内容。", [])

        if body.get("code") != 200:
            return (f"没有查到视频 #{video_id}：{body.get('msg')}", [])

        data = body.get("data") or {}
        card = [_to_card(data)] if data.get("videoId") else []
        head = (
            f"视频 <<{data.get('title')}>>（#{data.get('videoId')}）\n"
            f"作者：{data.get('nickName') or '未知'}｜时长：{data.get('duration') or 0} 秒"
        )
        if not data.get("hasText"):
            return (head + "\n这个视频还没有可读文案（可能是纯音乐或纯画面）。"
                           "可以按标题和作者信息回答，但不要编造视频讲了什么。", card)
        tip = "（原文较长，只给了前面一部分）" if data.get("truncated") else ""
        return (
            head
            + f"\n以下是从画面/口播里提取的文字{tip}：\n\"\"\"\n{data.get('coreText')}\n\"\"\"\n"
            + "只依据以上文字回答；文字里没提到的内容不要补，识别错误可以直接指出。",
            card,
        )
    return get_video_coretext

# //找创作者工具
def _make_find_creator_tool(userId: int):
    """
    找创作者工具
    :param userId: java端透传 这边做闭包
    :return: Tool
    """
    @tool(response_format="content_and_artifact")
    async def find_creator(keyword: str,limit: int = 5):
        """
        根据关键词找创作者
        :param keyword: 关键词
        :param limit: 最多返回多少个结果 默认5 最多5
        :return:
        """
        try:
            body = await _post_java("/internal/tool/findCreators",
                              {"keyword": keyword,"limit": limit,"userId": userId})
        except Exception as e:
            print(f"[assistant] 找创作者工具调用失败: {e}")
            return ("创作者检索服务暂时不可用，不要编造博主名字。", [])

        if body.get("code") != 200:
            return (f"创作者检索服务调用失败: {body.get('msg')}", [])

        users = body.get("data") or []
        if not users:
            return (f"站内没有昵称含「{keyword}」的创作者。可以换个词，或者用 search_videos 找相关内容。", [])

        lines = [f"站内昵称含「{keyword}」的创作者共 {len(users)} 位："]
        for i,u in enumerate(users,1):
            desc = f" | 简介：{str(u.get('signature'))[:40]}" if u.get("signature") else ""
            lines.append(
                f"{i}. {u.get('nickname') or '未知'}"
                f"（{'已关注' if u.get('isFollowed') else '未关注'}）"
                f" | 粉丝：{u.get('followerCount') or 0}"
                f" | 获赞：{u.get('likeCount') or 0}"
                f" | 主页：/user/{u.get('userId')}" + desc
            )
        lines.append("回答时用上面的真实昵称和数字；想看他的作品可以再调 search_videos。")
        return ("\n".join(lines), [])
    return find_creator




