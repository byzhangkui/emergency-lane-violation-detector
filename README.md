# Emergency Lane Violation Detector

基于计算机视觉的高速公路应急车道违规占用检测系统

## 项目简介

本项目旨在通过视频分析技术，自动识别和检测高速公路上车辆违规占用应急车道的行为。系统可处理监控摄像头录像或实时视频流，自动标记违规车辆并生成报告。

## 主要功能

- 支持多种视频格式输入（MP4, AVI, MOV 等）
- 车辆检测与跟踪（YOLOv8 + ByteTrack）
- 车道线识别与应急车道区域划分（Hough 变换 / 手动多边形配置）
- 违规行为自动识别与标记
- 车辆颜色识别（HSV 色域分析）
- 车牌号识别（EasyOCR，支持蓝牌 / 绿牌）
- 车辆品牌识别（可加载自定义 ONNX 分类模型）
- 视频 OSD 时间戳提取（自动读取监控画面上的时间文字）
- 违规事件记录与统计（JSON + CSV 报告）
- 违规片段自动截取保存
- 可视化检测结果展示

## 项目结构

```
emergency-lane-violation-detector/
├── main.py                          # 主程序入口
├── requirements.txt                 # Python 依赖
├── .gitignore
├── config/
│   └── default.json                 # 默认配置文件
├── src/
│   ├── __init__.py
│   ├── lane_detector.py             # 车道线识别 & 应急车道区域划分
│   ├── vehicle_detector.py          # YOLOv8 车辆检测 & 跟踪
│   ├── vehicle_attributes.py        # 车辆属性识别（颜色、车牌、品牌）
│   ├── violation_detector.py        # 违规行为判定逻辑
│   ├── timestamp_ocr.py             # 视频 OSD 时间戳提取
│   ├── event_recorder.py            # 事件记录、片段截取、报告生成
│   └── visualizer.py                # 实时可视化绘制
└── output/                          # 运行时生成的输出目录
    ├── result.mp4                   # 标注后的完整视频
    ├── report.json                  # JSON 格式违规报告
    ├── report.csv                   # CSV 格式违规报告
    ├── screenshots/                 # 违规截图
    └── clips/                       # 违规视频片段
```

## 技术实现说明

### 整体处理流程

```
视频帧输入
  │
  ├─ 1. OSD 时间戳提取（EasyOCR，每 30 帧执行一次）
  ├─ 2. 应急车道区域检测（Hough 变换 / 手动配置）
  ├─ 3. 车辆检测与跟踪（YOLOv8 + ByteTrack）
  ├─ 4. 车辆属性识别
  │     ├─ 颜色识别（HSV 色域分析）
  │     ├─ 车牌识别（蓝/绿底筛选 + EasyOCR）
  │     └─ 品牌识别（ONNX 模型 / COCO 粗分类）
  ├─ 5. 违规判定（底部中心点连续 N 帧在应急车道内）
  ├─ 6. 违规事件保存（截图 + 片段 + 报告）
  └─ 7. 可视化叠加绘制
```

### 各模块说明

| 模块 | 文件 | 技术方案 |
|------|------|---------|
| 车道检测 | `lane_detector.py` | Canny 边缘检测 + Hough 变换自动推断最右侧车道；也支持配置文件手动指定多边形区域 |
| 车辆检测 | `vehicle_detector.py` | YOLOv8 目标检测，筛选 COCO 中 car/motorcycle/bus/truck 四类，内置 ByteTrack 持续跟踪 |
| 颜色识别 | `vehicle_attributes.py` | 裁剪车辆中心区域，HSV 色空间分析；低饱和度判定黑/白/灰，高饱和度按像素投票判定红/橙/黄/绿/蓝/紫 |
| 车牌识别 | `vehicle_attributes.py` | 在车辆下半部分检测蓝底/绿底候选区（颜色过滤 + 长宽比 2.0~6.0），CLAHE 增强后 EasyOCR 识别，校验 >= 7 字符 |
| 品牌识别 | `vehicle_attributes.py` | 优先使用自定义 ONNX 分类模型（配置 `brand.model_path`）；无模型时回退到 COCO class_id 粗分类（小型轿车/摩托车/公交车/货车） |
| 时间戳提取 | `timestamp_ocr.py` | 对画面可配置 ROI（默认顶部 8%）做二值化 + EasyOCR，支持 `YYYY-MM-DD HH:MM:SS`、`YYYY/MM/DD`、`YYYY年MM月DD日` 等多种格式 |
| 违规判定 | `violation_detector.py` | 以车辆 bbox 底部中心点为基准，连续 N 帧（默认 15）位于应急车道多边形内即判定违规 |
| 事件记录 | `event_recorder.py` | 自动保存违规截图（标注 bbox + 属性）、截取前后各 3 秒的视频片段、生成 JSON/CSV 统计报告 |
| 可视化 | `visualizer.py` | 实时绘制：应急车道半透明覆盖、检测框（绿色正常/红色违规）、多行标签（类型、颜色、品牌、车牌）、左上角统计面板 |

## 环境要求

- Python >= 3.10
- CUDA（可选，GPU 加速推理）

### 依赖库

| 库 | 用途 |
|----|------|
| `opencv-python >= 4.8.0` | 视频读写、图像处理、车道检测 |
| `ultralytics >= 8.0.0` | YOLOv8 车辆检测与跟踪 |
| `numpy >= 1.24.0` | 数值计算 |
| `easyocr >= 1.7.0` | 车牌识别、OSD 时间戳识别 |

## 本地调试

### 1. 克隆项目

```bash
git clone https://github.com/byzhangkui/emergency-lane-violation-detector.git
cd emergency-lane-violation-detector
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

首次运行时，YOLOv8 会自动下载预训练权重 `yolov8n.pt`，EasyOCR 会自动下载中文识别模型。

### 4. 准备测试视频

将高速公路监控视频放到项目目录下，例如 `test.mp4`。

### 5. 运行检测

```bash
# 带实时画面显示
python main.py test.mp4

# 无界面模式（服务器 / 无显示器环境）
python main.py test.mp4 --no-show

# 指定自定义配置文件
python main.py test.mp4 -c config/custom.json
```

### 6. 调试技巧

**调整应急车道区域**：如果自动检测不准确，在 `config/default.json` 中手动指定多边形坐标：

```json
{
    "lane": {
        "emergency_lane_region": [[800,300], [900,600], [1280,600], [1280,300]],
        "use_auto_detect": false
    }
}
```

**调整违规灵敏度**：修改 `min_frames_in_lane` 值，越小越灵敏（可能误报），越大越严格：

```json
{
    "violation": {
        "min_frames_in_lane": 10
    }
}
```

**调整 OSD 时间戳识别区域**：如果时间戳不在画面顶部，修改 `roi_ratio`（格式 `[x_start, y_start, x_end, y_end]`，比例值 0.0~1.0）：

```json
{
    "timestamp": {
        "roi_ratio": [0.0, 0.92, 0.5, 1.0]
    }
}
```

**关闭不需要的功能**：

```json
{
    "plate": { "enabled": false },
    "brand": { "enabled": false },
    "timestamp": { "enabled": false }
}
```

## 部署与运行

### 方式一：直接部署

```bash
# 安装系统依赖（Ubuntu/Debian）
sudo apt update
sudo apt install -y python3 python3-pip python3-venv libgl1-mesa-glsl libglib2.0-0

# 克隆并安装
git clone https://github.com/byzhangkui/emergency-lane-violation-detector.git
cd emergency-lane-violation-detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 运行（服务器通常无显示器，使用 --no-show）
python main.py /path/to/video.mp4 --no-show
```

### 方式二：Docker 部署

```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glsl libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENTRYPOINT ["python", "main.py"]
```

构建并运行：

```bash
docker build -t lane-violation-detector .
docker run --rm -v $(pwd)/videos:/videos -v $(pwd)/output:/app/output \
    lane-violation-detector /videos/test.mp4 --no-show
```

如需 GPU 加速，使用 NVIDIA 容器运行时：

```bash
docker run --rm --gpus all \
    -v $(pwd)/videos:/videos -v $(pwd)/output:/app/output \
    lane-violation-detector /videos/test.mp4 --no-show
```

### 方式三：批量处理脚本

```bash
#!/bin/bash
INPUT_DIR="/data/videos"
for video in "$INPUT_DIR"/*.mp4; do
    echo "Processing: $video"
    python main.py "$video" --no-show -c config/default.json
    # 将 output 重命名，避免被下一个视频覆盖
    mv output "output_$(basename "$video" .mp4)"
done
```

## 输出说明

运行结束后在 `output/` 目录生成以下内容：

| 文件 | 说明 |
|------|------|
| `result.mp4` | 标注了检测框、应急车道区域、违规标记的完整视频 |
| `report.json` | JSON 格式违规报告，包含所有违规事件详情 |
| `report.csv` | CSV 格式报告，列：序号、追踪ID、车辆颜色、车牌号、车辆品牌、视频时间、起止帧、起止时间、持续时间 |
| `screenshots/` | 每次违规触发时的截图，标注了 bbox 和车辆属性 |
| `clips/` | 每次违规事件前后各 3 秒的视频片段（MP4） |

### 报告示例（JSON）

```json
{
  "video_source": "highway_cam_01.mp4",
  "generated_at": "2025-01-15T14:30:00",
  "total_violations": 3,
  "violations": [
    {
      "index": 1,
      "track_id": 5,
      "vehicle_color": "白",
      "vehicle_plate": "京A12345",
      "vehicle_brand": "小型轿车",
      "video_timestamp": "2025-01-15 08:32:15",
      "start_frame": 450,
      "end_frame": 620,
      "start_time": 18.0,
      "end_time": 24.8,
      "duration_seconds": 6.8
    }
  ]
}
```

## 配置参数说明

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `model.name` | `yolov8n.pt` | YOLOv8 模型权重，可换用 `yolov8s.pt` / `yolov8m.pt` 提升精度 |
| `model.confidence_threshold` | `0.5` | 检测置信度阈值 |
| `model.vehicle_classes` | `[2,3,5,7]` | COCO 类别 ID（car, motorcycle, bus, truck） |
| `lane.emergency_lane_region` | `[]` | 手动指定应急车道多边形坐标，空则自动检测 |
| `lane.use_auto_detect` | `true` | 是否启用自动车道线检测 |
| `violation.min_frames_in_lane` | `15` | 车辆连续多少帧在应急车道内才判定违规 |
| `plate.enabled` | `true` | 是否启用车牌识别 |
| `brand.enabled` | `true` | 是否启用品牌识别 |
| `brand.model_path` | `""` | 自定义品牌分类 ONNX 模型路径 |
| `timestamp.enabled` | `true` | 是否启用 OSD 时间戳提取 |
| `timestamp.roi_ratio` | `[0,0,1,0.08]` | 时间戳 OCR 区域（比例值） |
| `timestamp.ocr_interval_frames` | `30` | 每隔多少帧执行一次 OCR |
| `output.save_clips` | `true` | 是否保存违规视频片段 |
| `output.save_screenshots` | `true` | 是否保存违规截图 |
| `output.clip_padding_seconds` | `3` | 违规片段前后各截取的秒数 |
