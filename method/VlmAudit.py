import json
import os
import asyncio
import dashscope
from dashscope import MultiModalConversation
import uuid
from .ExtractFrames import extract_frames
from schemes.AuditResult import auditResult
import base64
from PIL import Image
import io


dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"

# 图像预处理，压缩图片大小(直接将原图传给模型非常慢并且耗费token)并转换为 base64 编码
def encode_image_base64_compressed(image_path: str, max_size: int = 720, quality: int = 60) -> str:
    img = Image.open(image_path)
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

# 解决同步阻塞 阿里云的sdk是同步调用的 会卡在那里等结果 应该扔给后台线程池执行
def _call_vlm_sync(content: list) -> str:
    """同步调用 DashScope VLM，在线程池中执行，避免阻塞事件循环"""
    messages = [{"role": "user", "content": content}]
    response = MultiModalConversation.call(
        api_key=os.getenv("DASHSCOPE_API_KEY_MONETRY", ""),
        model="qwen-vl-ocr",
        messages=messages,
        timeout=120,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Qwen-VL 调用失败: status={response.status_code}, code={response.code}, message={response.message}"
        )
    return response.output.choices[0].message.content[0]["text"]

async def qwen_vl_client(content: list) -> str:
    return await asyncio.to_thread(_call_vlm_sync, content)


async def vlm_audit(video_path: str, title: str, description: str, duration: int) -> auditResult:
    frames = extract_frames(video_path, 5, "/tmp/audit_frames_vlm" + str(uuid.uuid4()) ) #后续得用uuid生成临时文件夹 否则高并发的时候会出错
    content = [
        {"text": f"""你是短视频内容审核员。请根据以下信息判断视频是否违规,若无违规则返回pass 不确定则返回review 确定违规返回block。
视频标题：{title}
视频描述：{description}
视频时长：{duration} 秒
以下是视频的 5 个关键帧（按时间顺序）：

请判断是否包含以下违规内容：
- 涉政：政治敏感人物、标志、事件
- 涉黄：裸露、性暗示
- 暴力：血腥、打斗、武器
- 广告：二维码、联系方式、导流信息
- 低俗：不雅动作、粗俗内容

返回 JSON：
{{
  "verdict": "pass/review/block pass=通过 review=存疑 block=违规",
  "category": "违规类型：涉政/涉黄/广告/其他/无",
  "reason": "判断理由"
}}"""}
    ]
    try:
        for frame in frames:
            # 将图片编码为 base64 追加到content中
            b64 = encode_image_base64_compressed(frame)
            content.append({"image": f"data:image/jpeg;base64,{b64}"})

        response_text = await qwen_vl_client(content)
        # 结果清洗跟解析 （"""json"""）
        text = response_text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()  # 拿到纯json字符串
        result = json.loads(text)
        return auditResult(
            verdict=result["verdict"],
            category=result.get("category") or "无",
            reason=result.get("reason") or "",
            raw_content=json.dumps(result, ensure_ascii=False)
        )
    except Exception as e:
        print(f"Qwen-VL 审核出错: {e}")
        return auditResult(
            verdict="block",
            category="其他",
            reason="Qwen-VL 审核出错",
            raw_content=str(e)
        )
    finally:
        # 删除临时图片
        for frame in frames:
            os.remove(frame)
