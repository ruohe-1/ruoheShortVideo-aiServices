"""
图文审核 下载图片 → NSFW 涉黄 → OCR 敏感词 → VLM 综合判断
复用 QuickFilter 的模型与 VlmAudit 的 base64 预处理，不重复造轮子
"""
import json
import os
import tempfile

import httpx

from schemes.AuditResult import auditResult
from method.QuickFilter import nsfw_classifier, ocr
from method.SensitiveRules import contains_sensitive
from method.VlmAudit import encode_image_base64_compressed, qwen_vl_client


MAX_IMAGES = 9
NSFW_BLOCK = 0.85

async def _download(url: str,dst: str) -> None:
    """
    下载图片
    :param url: 图片 url
    :param dst: 保存路径
    :return:
    """
    async with httpx.AsyncClient(timeout=20.0,follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        with open(dst,"wb") as f:
            f.write(resp.content)

async def image_audit(images: list[str],title: str,description: str) -> auditResult:
    """
    图文作品审核。返回结构跟视频审核完全一致（verdict/category/reason/raw_content）
    :param images: 图片 url 列表
    :param title: 标题
    :param description: 描述
    :return: auditResult
    """
    urls = [u for u in (images or []) if u][:MAX_IMAGES]
    if not urls:
        return auditResult(verdict="review",category="其他",reason="没有可审核的图片")
    # 创建临时目录
    tmp_dir = tempfile.mkdtemp(prefix="ima_audit_")
    paths: list[str] = []
    try:
        # 下载OSS
        for i,url in enumerate(urls):
            path = os.path.join(tmp_dir,f"{i}.jpg")
            await _download(url,path)
            paths.append(path)

        # NSFW 涉黄检测
        for i,path in enumerate(paths):
            prob = await nsfw_classifier(path)
            if prob >= NSFW_BLOCK:
                return auditResult(
                    verdict="block",category="涉黄",
                    reason=f"第{i+1}张图片涉黄,置信度 {prob:.2f}",
                    raw_content=json.dumps({"index": i, "nsfw": prob}, ensure_ascii=False)
                )
        # OCR 敏感词检测
        texts: list[str] = []
        for path in paths:
            text = await ocr(path)
            if text:
                texts.append(text)
        joined = " ".join(texts)
        hit = await contains_sensitive(joined) if joined else []
        # 如果存在敏感词
        if hit:
            return auditResult(
                verdict="block",category="涉政",
                reason=f"图片文字命中敏感词：{'、'.join(hit[:5])}",
                raw_content=joined[:1000],
            )
        # 综合VLM 判断 最多取前 3 张，避免 token 爆炸
        content = [{"text": f"""你是短视频社区的内容审核员，现在审核一条"图文"作品。
作品标题：{title}
作品正文：{description or '（无）'}
图片中的文字（OCR，可能为空）：{joined[:800] or '（无）'}

下面是作品配图。请判断是否包含以下违规内容：
- 涉政：政治敏感人物、标志、事件
- 涉黄：裸露、性暗示
- 暴力：血腥、打斗、武器
- 广告：二维码、联系方式、导流信息
- 低俗：不雅画面、粗俗内容
请只返回 JSON，严格如下格式：
{{"verdict":"pass/review/block","category":"涉政/涉黄/广告/其他/无","reason":"判断理由"}}
"""}]
        for path in paths[:3]:
            content.append({"image": "data:image/jpeg;base64," + encode_image_base64_compressed(path)})

        raw_text = await qwen_vl_client(content)
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        result = json.loads(text)
        return auditResult(
            verdict=result.get("verdict") or "review",
            category=result.get("category") or "无",
            reason=result.get("reason") or "",
            raw_content=json.dumps(result,ensure_ascii=False)
        )
    except Exception as e:
        print(f"[ImageAudit] 图文审核异常: {e}")
        return auditResult(
            verdict="review",category="其他",reason=f"图文审核异常:{e}", raw_content=str(e))

    finally:
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

