import torch
import json
import os
import uuid
# 禁用 oneDNN/MKLDNN，避免部分 CPU 上的 fused_conv2d 报错
from rapidocr_onnxruntime import RapidOCR
import ahocorasick
from schemes.AuditResult import auditResult
from method import ExtractFrames
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import threading,traceback
_ocr_lock = threading.Lock()
_nsfw_tried = False # 只尝试一次，失败就永久跳过（别每帧重试）
# 全局加载一次，不要每次调用都加载
_nsfw_processor = None
_nsfw_model = None
_nsfw_available = False  # 是否成功加载NSFW模型
_ocr_engine = None
_sensitive_automaton = None


# 图像涉黄检测
"""
图像涉黄检测
采用 HuggingFace上的开源模型 "Falconsai/nsfw_image_detection"
全局加载一次，不要每次调用都加载
如果加载失败就把 _nsfw_available 置为 False 后面判断时就不会加载模型了
12.7 已经改为并发加载模型 只试一次 失败就永久跳过 加上走本地目录
"""
def _load_nsfw_model():
    global _nsfw_processor, _nsfw_model, _nsfw_available,_nsfw_tried
    if _nsfw_model is not None or _nsfw_tried:
        return
    _nsfw_tried = True # 先置位：并发/重试都不会再进来
    try:
        #12.7 优先用 NSFW_MODEL_PATH（本地目录，最稳 得下载）；否则走 HF 缓存/仓库
        local_dir = (os.getenv("NSFW_MODEL_PATH") or "").strip()
        model_name = local_dir or "Falconsai/nsfw_image_detection"
        #12.7 HF_HUB_OFFLINE=1 时只读本地缓存，不再发起网络请求（权重已下好就建议开着）
        local_only = (os.getenv("HF_HUB_OFFLINE","0") == "1") or bool(local_dir)
        kwargs = {"local_files_only": local_only}
        print(f"[QuickFilter] 正在加载NSFW模型: {model_name} (local_only={local_only})")
        _nsfw_processor = AutoImageProcessor.from_pretrained(model_name,use_fast=False,**kwargs)
        try:        
            _nsfw_model = AutoModelForImageClassification.from_pretrained(
                model_name,
                use_safetensors=True,
                **kwargs
            )
        except Exception:
            _nsfw_model = AutoModelForImageClassification.from_pretrained(model_name, **kwargs)
        _nsfw_model.eval()
        _nsfw_available = True
        print("[QuickFilter] NSFW模型加载成功，已启用图像涉黄检测")
    except Exception as e:
        print("[WARN] NSFW模型加载失败，已跳过图像涉黄检测。原因:", e)
        _nsfw_processor = None
        _nsfw_model = None
        _nsfw_available = False
        print("[WARN] NSFW模型加载失败，已跳过图像涉黄检测：")
        traceback.print_exc()

# 涉黄检测
"""
涉黄检测
nsfw_classifier 接收一张图片返回涉黄置信度 0~1，>0.85 判定为涉黄
"""
async def nsfw_classifier(image_path: str) -> float:
    """
    返回涉黄置信度 0~1，>0.85 判定为涉黄
    如果模型不可用则返回 0.0（不拦截）
    """
    _load_nsfw_model()
    if not _nsfw_available or _nsfw_model is None or _nsfw_processor is None:
        return 0.0

    try:
        image = Image.open(image_path).convert("RGB")
        inputs = _nsfw_processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = _nsfw_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0]

        nsfw_idx = _nsfw_model.config.label2id.get("nsfw", 1)
        return float(probs[nsfw_idx])
    except Exception as e:
        print("[WARN] NSFW推理失败，跳过该帧:", e)
        return 0.0


# OCR —— 使用 RapidOCR（ONNX Runtime，无 PaddlePaddle 依赖）
def _get_ocr():
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            try:
                _ocr_engine = RapidOCR()
                print("[QuickFilter] RapidOCR 初始化成功")
            except Exception as e:
                print("[WARN] RapidOCR初始化失败:", e)
                _ocr_engine = None
                traceback.print_exc()
    return _ocr_engine


"""
OCR 接收一张图片 返回识别出来的字符串 过滤掉置信度低于 0.7 的文字
"""
async def ocr(frame: str) -> str:
    try:
        ocr_engine = _get_ocr()
        if ocr_engine is None:
            return ""
        result, _ = ocr_engine(frame)
        if not result:
            return ""
        # result 格式: [[坐标, 文字, 置信度], ...]
        texts = [line[1] for line in result if line[2] > 0.7]
        return " ".join(texts)
    except Exception as e:
        print("[WARN] OCR识别失败，跳过该帧:", e)
        return ""


# 敏感文字检测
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


async def quick_filter(video_path: str, duration: int) -> auditResult:
    try:
        # 提取视频帧
        frames = ExtractFrames.extract_frames(video_path, 5, "/tmp/audit_frames")

        for idx, frame in enumerate(frames):
            # 图像涉黄检测（模型不可用时自动跳过）
            if _nsfw_available: #12.7 这边去掉路由守卫 不可用的时候返回0.0?
                nsfw_score = await nsfw_classifier(frame)
                if nsfw_score > 0.85:
                    return auditResult(
                        verdict="block",
                        category="涉黄",
                        reason=f"第{idx + 1}帧检测到色情内容(置信度{nsfw_score:.2f})",
                        raw_content=json.dumps({"nsfw": nsfw_score}, ensure_ascii=False)
                    )
            # OCR + 敏感词检测
            text = await ocr(frame)
            if text:
                hits = await contains_sensitive(text)
                if hits:
                    return auditResult(
                        verdict="block",
                        category="广告",
                        reason=f"第{idx + 1} 帧检测到敏感文字：{text[:50]}",
                        raw_content=json.dumps({"hits": hits, "text": text[:50]}, ensure_ascii=False)
                    )

        return auditResult(
            verdict="pass",
            category="无",
            reason="内容合规",
            raw_content=json.dumps({"nsfw_available": _nsfw_available, "ocr_ok": _ocr_engine is not None}, ensure_ascii=False)
        )
    except Exception as e:
        print("[ERROR] quick_filter 全局异常，转交VLM审核或返回review:", e)
        # 快速过滤本身崩溃了就别阻断主流程，交给 VLM 审核去兜底
        return auditResult(
            verdict="review",
            category="其他",
            reason=f"快速过滤异常（已跳过）:{e}",
            raw_content=json.dumps({"quick_filter_error": str(e)}, ensure_ascii=False)
        )