"""
把真实进度回传给java端
原则 上传失败不影响主流程 超时 2 秒、异常只打印
"""
from dotenv import load_dotenv
import os
import httpx
load_dotenv()
JAVA_BASE_URL = os.getenv("JAVA_BASE_URL","http://127.0.0.1:8080")
INTERNAL_TOKEN = os.getenv("INTERNAL_TOKEN","")

async def report(task_id: str,progress: int ,msg: str) -> None:
    if not task_id:
        return
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.post(
                f"{JAVA_BASE_URL}/internal/tool/taskProgress",
                headers={"X-Internal-Token": INTERNAL_TOKEN},
                json={"taskId": task_id,"progress": progress,"msg": msg}
            )
    except Exception as e:
        print(f"[progress] 上报失败（忽略）: {e}")

async def report_state(state: dict,progress: int, msg: str) -> None:
    """节点里用这个：直接从 state 取 task_id，节点代码不用关心它"""
    await report(state.get("task_id",""),progress, msg)
