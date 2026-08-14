import os
import uuid
import json
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

# ========== 正确的导入方式 ==========
# 1. 从 src_control 导入 ACL 控制函数
from src_control import init_acl, deinit_acl

# 2. 从 utils_reid 导入图片分类函数
from utils_reid import classify_mode

# 3. 从 main 导入类、函数，以及整个模块（用于动态覆盖全局变量）
import main as main_module
from main import YoloV11, Reid, infer_iter

# ========== 全局配置 ==========
MODEL_DET_VIS = "det_model/det_vis.om"
MODEL_DET_THER = "det_model/det_ther.om"
MODEL_REID_VIS2VIS = "reid_model/re_id_vis2vis.om"
MODEL_REID_VIS2THER = "reid_model/re_id_vis2ther.om"
MODEL_REID_THER2VIS = "reid_model/re_id_ther2vis.om"
MODEL_REID_THER2THER = "reid_model/re_id_ther2ther.om"
DEVICE_ID = 0
QUERY_DIR = "./query"          # 查询图片根目录
OUTPUT_DIR = "./output"
TEMP_DIR = "./temp"

# 全局模型对象
det_model_vis = None
det_model_ther = None
reid_model_v2v = None
reid_model_v2t = None
reid_model_t2v = None
reid_model_t2t = None
acl_context = None

app = FastAPI(title="视频推理服务")

# ========== 启动事件 ==========
@app.on_event("startup")
def startup():
    global det_model_vis, det_model_ther
    global reid_model_v2v, reid_model_v2t, reid_model_t2v, reid_model_t2t
    global acl_context

    # 1. 创建目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    # 2. 初始化 ACL
    acl_context = init_acl(DEVICE_ID)
    print(f"ACL 初始化完成，设备 {DEVICE_ID}")

    # 3. 加载所有模型
    det_model_vis = YoloV11(MODEL_DET_VIS)
    det_model_ther = YoloV11(MODEL_DET_THER)
    reid_model_v2v = Reid(MODEL_REID_VIS2VIS)
    reid_model_v2t = Reid(MODEL_REID_VIS2THER)
    reid_model_t2v = Reid(MODEL_REID_THER2VIS)
    reid_model_t2t = Reid(MODEL_REID_THER2THER)

    # ===== 核心修复：动态覆盖 main 模块的全局变量 =====
    # 因为 infer_iter 内部会读取 main.interval, main.reid_threshold
    # 以及 main.reid_model1~4，所以必须在这里注入
    main_module.score_threshold = 0.3
    main_module.reid_threshold = -15
    main_module.interval = 5

    main_module.reid_model1 = reid_model_v2v
    main_module.reid_model2 = reid_model_v2t
    main_module.reid_model3 = reid_model_t2v
    main_module.reid_model4 = reid_model_t2t

    print("所有模型加载完成，全局变量已注入 main 模块")

@app.on_event("shutdown")
def shutdown():
    global acl_context
    for m in [det_model_vis, det_model_ther, reid_model_v2v, reid_model_v2t, reid_model_t2v, reid_model_t2t]:
        if m:
            m.release()
    if acl_context:
        deinit_acl(acl_context, DEVICE_ID)
    print("资源已释放")

# ========== 辅助处理函数 ==========
def process_video_sync(video_path: str, output_path: str, file_name: str, query_dir: str, query_mode: str):
    """同步处理视频（由后台任务调用）"""
    # 根据模态选择检测模型
    if 'vis' in file_name:
        det_model = det_model_vis
    elif 'ther' in file_name:
        det_model = det_model_ther
    else:
        raise ValueError("视频名称必须包含 'vis' 或 'ther'")

    # 直接调用原脚本的 infer_iter（此时 main 模块的全局变量已被覆盖）
    infer_iter(video_path, output_path, det_model, file_name, query_dir, query_mode)
    return output_path

# ========== API 路由 ==========
@app.post("/process_video")
async def process_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    mode: Optional[str] = Query(None, description="vis 或 therm"),
    query_dir: Optional[str] = Query(QUERY_DIR, description="查询图片根目录，内部应包含 vis/ther 子文件夹")
):
    # 1. 生成任务ID并保存上传的视频
    task_id = str(uuid.uuid4())
    temp_video_path = os.path.join(TEMP_DIR, f"{task_id}_{video.filename}")
    with open(temp_video_path, "wb") as f:
        content = await video.read()
        f.write(content)

    # 2. 判断模态
    if mode:
        query_mode = mode
        file_name = video.filename
    else:
        if "vis" in video.filename.lower():
            query_mode = "vis"
        elif "ther" in video.filename.lower() or "ir" in video.filename.lower():
            query_mode = "ther"
        else:
            raise HTTPException(400, "无法判断模态，请指定 mode 参数")
        file_name = video.filename

    # 3. 检查根目录是否存在
    if not os.path.exists(query_dir):
        raise HTTPException(400, f"查询目录 {query_dir} 不存在")

    # ========== 核心修正：严格遵循原始 classify_mode 逻辑 ==========
    # 调用分类函数，获取可见光和红外身份子目录列表
    query_vis, query_IR = classify_mode(query_dir)

    # 根据当前模态选择对应的列表，并取第一个元素作为实际查询目录
    actual_query_dir = None
    if query_mode == 'vis':
        if query_vis:
            actual_query_dir = query_vis[0]   # 取第一个可见光身份子目录
        else:
            raise HTTPException(400, f"目录 {query_dir} 中没有可见光（vis）身份子文件夹")
    else:  # therm
        if query_IR:
            actual_query_dir = query_IR[0]    # 取第一个红外身份子目录
        else:
            raise HTTPException(400, f"目录 {query_dir} 中没有红外（ther）身份子文件夹")

    print(f"自动匹配到查询目录: {actual_query_dir}")

    # 4. 输出路径
    output_filename = f"{task_id}_out_{video.filename}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # 5. 后台执行（传入 actual_query_dir 而不是根目录）
    background_tasks.add_task(
        process_video_sync,
        temp_video_path,
        output_path,
        file_name,
        actual_query_dir,   # 传入具体身份子目录
        query_mode
    )

    return {
        "task_id": task_id,
        "status": "processing",
        "download_url": f"/download/{task_id}"
    }

@app.get("/download/{task_id}")
async def download_result(task_id: str):
    for f in os.listdir(OUTPUT_DIR):
        if f.startswith(task_id):
            file_path = os.path.join(OUTPUT_DIR, f)
            return FileResponse(file_path, filename=f, media_type="video/mp4")
    raise HTTPException(404, "任务未完成或结果文件不存在")

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)