
#内容提取
import aiofiles
import os
import httpx
import uuid
import asyncio
from langfuse import observe

from method import ExtractFrames
# 禁用 oneDNN/MKLDNN，避免部分 CPU 上的 fused_conv2d 报错
from method.QuickFilter import _get_ocr
from method.VlmAudit import encode_image_base64_compressed,qwen_vl_client
_ocr_engine = None
# OCR —— 使用 RapidOCR（ONNX Runtime，无 PaddlePaddle 依赖）
# def _get_ocr():
#     global _ocr_engine
#     if _ocr_engine is None:
#         try:
#             _ocr_engine = RapidOCR()
#             print("[QuickFilter] RapidOCR 初始化成功")
#         except Exception as e:
#             print("[WARN] RapidOCR初始化失败:", e)
#             _ocr_engine = None
#     return _ocr_engine

async def download_video(url: str, dst_dir: str) -> str:
    """下载OSS视频到本地临时目录"""
    # 创建目录 如果没有就自动创建，如果已经有了也不会报错
    os.makedirs(dst_dir, exist_ok=True)
    # 用 UUID 可以保证每次下载的文件名都不一样，完美解决并发冲突
    path = os.path.join(dst_dir, f"{uuid.uuid4()}.mp4")
    #
    # 创建异步 HTTP 客户端，设置超时时间为 120 秒，自动跟随重定向
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        # 流式下载
        async with client.stream("GET", url) as response:
            response.raise_for_status() # 抛出异常
            # with open(path, "wb") as f: 这个是错的 因为后续write会返回整数 await整数错误 用上 aiofiles 底层把你的同步文件操作丢到了线程池里执行，这样就不会阻塞主事件循环了
            async with aiofiles.open(path, "wb") as f:
                async for chunk in response.aiter_bytes():
                    await f.write(chunk)
    return path

# 提取视频文字
@observe(name="extract_ocr_text")
async def extract_ocr_text(video_path:str,workdir: str,on_frame=None) -> str:
    """抽帧 + OCR 去重后拼接"""
    frame_dir = os.path.join(workdir, "frames_ocr") # 抽帧目录
    frames = await asyncio.to_thread(ExtractFrames.extract_frames, video_path, 6,frame_dir) # 抽帧
    ocr = _get_ocr() # 获取 OCR 引擎
    if not ocr or not frames:
        return ""
    lines = [] # 保存文字
    total = len(frames)
    # for frames in frames:
    #     try:
    #         # OCR [[坐标, 文字, 置信度], ...]
    #         res,_ = await asyncio.to_thread(ocr, frames) # OCR同步？
    #         if not res: continue
    #         for line in res:
    #             if len(line) >= 3 and line[2] > 0.7: # 置信度过滤
    #                 text = line[1].strip()
    #                 if text:
    #                     lines.append(text)
    #     except Exception as e:
    #         print("[extract_ocr_text] OCR识别失败 跳过该帧:", e)
    #         continue
    for idx,frame in enumerate(frames,1):
        try:  #OCR [[坐标, 文字, 置信度], ...]
            res,_ = await asyncio.to_thread(ocr,frame)
            if res:
                for line in res:
                    if len(line) >= 3 and line[2] > 0.7:
                        text = line[1].strip()
                        if text:
                            lines.append(text)
        except Exception as e:
            print("[extract_ocr_text] OCR识别失败 跳过该帧:", e)
        # 每帧回调一次
        if on_frame:
            await on_frame(idx,total)
    # 去重 保留顺序 去掉完全一样的行 (同一个字幕可能出现在连续好几帧，拼起来会特别冗长还影响后面总结 agent 的压缩效果)
    seen = set()
    uniq = []
    for l in  lines:
        if l in seen:
            continue
        seen.add(l)
        uniq.append(l)
    return "\n".join(uniq)

@observe(name="extract_by_vlm_if_needed")
async def extract_by_vlm_if_needed(video_path: str,workdir: str,ocr_text: str) -> str:
    """OCR文本太少时用VLM补充信息"""
    if len(ocr_text.strip()) >= 10: # OCR文本多的情况 这个得看视频类型 比如有些文字不多但主题很明确的也不需要用
        return ""
    frame_dir = os.path.join(workdir, "frames_vlm")
    frames = await asyncio.to_thread(ExtractFrames.extract_frames, video_path, 3,frame_dir)
    content = [{"text":
                "请用简洁客观的语言描述这个视频的画面内容、场景、人物、动作、可能出现的文字。不要夸张修饰，只陈述事实。"
    }]
    for f in frames:
        try:
            b64 = encode_image_base64_compressed(f, max_size=720,quality=60)
            content.append({"image": f"data:image/jpeg;base64,{b64}"})
        except:
            pass

    try:
        desc = await qwen_vl_client(content)
        return desc.strip()
    except Exception as e:
        print("[extract_by_vlm_if_needed] VLM调用失败:", e)
        return ""
