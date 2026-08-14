# CMCS_ReID


基于华为昇腾 **Atlas 200I DK A2** 的跨模态跨场景行人重识别与跟踪系统，将"检测—重识别—跟踪"整合为端到端推理流水线，并面向低算力边缘设备完成全链路工程优化。

> 第20届中国研究生电子设计竞赛东北赛区二等奖作品。

---

## 项目简介

本项目以 Atlas 200I DK A2（8 TOPS 算力）为部署平台，构建可见光/红外双模态下的行人检测、跨模态重识别与轨迹跟踪一体化系统。核心 pipeline 采用 **YOLOv11 检测 + 多分支跨模态 ReID + 卡尔曼滤波跟踪** 架构，通过对推理代码、模型转换、预处理与多线程调度的端到端重构，在精度损失小于 3% 的前提下将整体推理帧率从 9.8 fps 提升至 38 fps。

系统提供命令行批处理、PyQt5 可视化界面与 FastAPI 异步服务三种使用入口，适配离线视频分析、摄像头实时推理与局域网任务下发等多种应用场景。

---

## 系统特性

### 算法侧
- **YOLOv11 实时行人检测**：640×640 输入，letterbox + NMS 后处理，分别训练可见光与红外检测模型。
- **跨模态重识别**：维护 `vis2vis / vis2ther / ther2vis / ther2ther` 四个 ReID 模型，依据 query 模态与 gallery 模态自动路由，支持任意模态组合检索。
- **多特征融合检索**：对每张图像提取原始 + 水平翻转共 6 路特征（含主干特征与注意力特征），相似度矩阵加权聚合后输出 Top-K 匹配。
- **自适应卡尔曼跟踪**：基于 OpenCV KalmanFilter 封装 `AdaptiveTracker`，由检测结果初始化状态，丢失帧数超阈值自动终止轨迹，避免长时漂移。
- **匹配域动态筛选**：通过检测置信度、IoU 与重识别距离联合过滤候选框，下游 ReID 候选量减少约 84%。

### 部署侧
- **AscendCL 全链路适配**：基于 `acl` Python 接口重构模型加载/推理/释放逻辑（见 [base_model.py](file:///e:/Github提交项目/CMCS_ReID/base_model.py)）；通过 ATC 工具将 PyTorch 权重转换为 `.om` 离线模型。
- **静态 AIPP 预处理**：将 Resize 与归一化算子固化进模型，节省约 30% 预处理耗时。
- **DVPP 硬件编解码**：通过 `acllite` 调用 DVPP VDEC 处理 H.264/H.265 裸流，支持 4 路视频并发推理（单路约 10 fps），见 [dvpp.py](file:///e:/Github提交项目/CMCS_ReID/dvpp.py)。
- **模型压缩**：对检测与 ReID 模型执行结构化剪枝（稀疏率 60%）与 INT8 训练后量化，平衡精度与吞吐。
- **多线程流水线**：视频读取、推理、结果写入分线程执行，结合共享 Tensor 缓冲区降低数据拷贝开销。

### 工程侧
- **PyQt5 可视化界面**：支持 Query 图片选择、视频上传、参数（interval / 置信度 / 重识别阈值）滑块调节、实时预览与进度展示，见 [qt_demo.py](file:///e:/Github提交项目/CMCS_ReID/qt_demo.py)。
- **FastAPI 异步服务**：视频上传与 NPU 推理解耦，`BackgroundTasks` 调度异步任务，局域网任务下发端到端响应 < 3 s，入队延迟 < 50 ms，见 [fastapi_app.py](file:///e:/Github提交项目/CMCS_ReID/fastapi_app.py)。
- **稳定性保障**：24 小时压力测试下 FPS 波动 ±4 fps，内存占用稳态约 2.6 GB，无阶梯式泄漏；推理异常时触发降级跳帧，保障持续可用。

---

## 系统架构

```
┌──────────────┐   ┌────────────────┐   ┌──────────────────┐   ┌──────────────┐
│ 视频流输入    │──▶│ YOLOv11 检测    │──▶│ 跨模态 ReID 检索  │──▶│ 卡尔曼跟踪   │
│ (CV/DVPP/摄像头) │   │ (vis/ther 两路) │   │ (4 模型组合路由)  │   │ (AdaptiveTracker) │
└──────────────┘   └────────────────┘   └──────────────────┘   └──────┬───────┘
                                                                     │
                                                          ┌──────────▼──────────┐
                                                          │  异步视频写入 / UI 展示 │
                                                          └─────────────────────┘
```

---

## 目录结构

```
CMCS_ReID/
├── acllite/                # AscendCL Lite 辅助库（DVPP 解码、视频捕获等）
│   ├── videocapture.py
│   ├── dvpp_vdec.py
│   ├── cameracapture.py
│   └── constants.py
├── base_model.py           # 模型基类：加载 .om、构建 dataset、推理与释放
├── src_control.py          # ACL 初始化 / 去初始化
├── utils_det.py            # 检测后处理：letterbox、scale_coords、NMS、子图裁剪
├── utils_reid.py           # ReID 预处理、特征检索、结果可视化
├── utils_track.py          # KalmanFilter 与 AdaptiveTracker、异步视频写入器
├── main.py                 # 基础版推理入口（视频批处理）
├── app.py                  # 支持视频/摄像头双模式的推理入口
├── ui.py                   # 重构后的 AutoReID 模块（带 AutoReID 类）
├── camera.py               # 摄像头实时推理版本
├── dvpp.py                 # 基于 DVPP 硬件解码的推理版本
├── qt_demo.py              # PyQt5 可视化交互界面
├── fastapi_app.py          # FastAPI 异步推理服务
├── det_model/              # 检测模型（det_vis.om / det_ther.om）
├── reid_model/             # 重识别模型（vis2vis / vis2ther / ther2vis / ther2ther）
├── videos/                 # 输入视频目录（文件名需含 vis 或 ther 标识模态）
├── video_output/           # 推理结果视频输出目录
├── query/                  # 查询图像目录（按 vis/ther 子目录组织）
└── images/                 # 检测子图与库图像缓存
```

---

## 环境依赖

### 硬件
- Atlas 200I DK A2（Ascend 310B AI 处理器，8 TOPS @ INT8）

### 软件
- Python 3.8+
- Mind SDK（Ascend-CANN-Toolkit，含 `acl` Python 包）
- ATC 模型转换工具
- FFmpeg（DVPP 路径需将 MP4 转 annex-b 裸流）

### Python 依赖

```
opencv-python
numpy
torch
torchvision
Pillow
tqdm
PyQt5
fastapi
uvicorn
av
```

---

## 快速开始

### 1. 准备模型

将训练好的检测与重识别模型通过 ATC 工具转换为 `.om` 格式，放置如下：

```
det_model/det_vis.om
det_model/det_ther.om
reid_model/re_id_vis2vis.om
reid_model/re_id_vis2ther.om
reid_model/re_id_ther2vis.om
reid_model/re_id_ther2ther.om
```

### 2. 准备数据

- 待推理视频放入 `videos/`，文件名需包含 `vis` 或 `ther` 以标识模态。
- 查询图像放入 `query/`，按身份子目录组织，子目录名同样需包含 `vis` 或 `ther`。

### 3. 选择运行入口

| 入口文件             | 适用场景                                          |
| -------------------- | ------------------------------------------------- |
| [main.py](file:///e:/Github提交项目/CMCS_ReID/main.py)         | 命令行批处理 `videos/` 下所有视频                  |
| [app.py](file:///e:/Github提交项目/CMCS_ReID/app.py)           | 视频与摄像头双模式切换                            |
| [dvpp.py](file:///e:/Github提交项目/CMCS_ReID/dvpp.py)         | 启用 DVPP 硬件解码的高吞吐版本                    |
| [qt_demo.py](file:///e:/Github提交项目/CMCS_ReID/qt_demo.py)   | PyQt5 可视化界面（参数调节、实时预览）            |
| [fastapi_app.py](file:///e:/Github提交项目/CMCS_ReID/fastapi_app.py) | FastAPI 异步推理服务，支持远程任务下发与结果下载 |

示例（命令行批处理）：

```bash
python main.py
```

示例（启动 API 服务）：

```bash
python fastapi_app.py
# 服务监听 0.0.0.0:8000
```

调用 API 提交推理任务：

```bash
curl -X POST "http://<device_ip>:8000/process_video" \
     -F "video=@test_vis.mp4" \
     -F "mode=vis"
```

返回 `task_id` 后通过 `/download/{task_id}` 下载结果视频。

### 4. 关键参数

| 参数              | 默认值 | 含义                                       |
| ----------------- | ------ | ------------------------------------------ |
| `interval`        | 5      | 检测/重识别的帧间隔，中间帧仅执行跟踪预测  |
| `score_threshold` | 0.3    | 检测置信度阈值                             |
| `reid_threshold`  | -15    | 重识别距离阈值（越小越严格）               |

---

## 测试场景

在以下真实监控场景中完成端到端验证，各场景 mAP 均保持 80% 以上：

- **校园**：验证遮挡条件下的重识别再关联能力。
- **商场**：验证人流密集场景下的 ID 切换抗干扰能力。
- **停车场**：验证多目标轨迹保持与跨视角一致性。
- **公路**：验证低光照条件下的检测召回与特征提取鲁棒性。

---

## 致谢

感谢华为昇腾社区提供的 Atlas 200I DK A2 开发板及 AscendCL 文档支持，以及 YOLOv11 与开源 ReID 研究社区的基础工作。

