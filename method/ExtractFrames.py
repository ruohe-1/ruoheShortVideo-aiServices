import subprocess
from typing import List
import os


#抽帧工具
def extract_frames(video_path: str,count: int,output_dir: str) -> List[str]:
    """
    均匀抽count帧
    :param video_path: 视频路径
    :param count: 抽取的帧数
    :param output_dir: 输出路径
    :return:
    """
    os.makedirs(output_dir, exist_ok=True) # 准备目录 确保输出文件夹存在
    duration = get_video_duration(video_path)
    interval = duration / (count + 1) #计算间隔 假设视频 60 秒，要抽 5 帧。interval = 60 / 6 = 10 秒。
    # count+1 是为了防止抽到第一秒跟最后一秒
    frames = []
    for i in range(1,count + 1):
        ts = interval * i
        output = f"{output_dir}/frame_{i}.jpg"
        subprocess.run([
            "ffmpeg", "-ss", str(ts), "-i", video_path,
            "-vframes", "1", "-q:v", "2", output, "-y"
        ], capture_output=True, timeout=10) # 超过10秒 则终止 防止主线程死锁
        if os.path.exists(output):
            frames.append(output)
    return frames

#获取视频时长
def get_video_duration(video_path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ], capture_output=True, text=True)
    return float(result.stdout.strip())


