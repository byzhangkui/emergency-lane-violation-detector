"""车辆检测与跟踪模块（基于 YOLOv8）"""

import numpy as np
from ultralytics import YOLO


# COCO 数据集中车辆相关类别: 2=car, 3=motorcycle, 5=bus, 7=truck
DEFAULT_VEHICLE_CLASSES = [2, 3, 5, 7]


class Detection:
    """单个检测结果。"""

    def __init__(self, bbox: tuple[int, int, int, int], confidence: float,
                 class_id: int, track_id: int | None = None):
        self.bbox = bbox          # (x1, y1, x2, y2)
        self.confidence = confidence
        self.class_id = class_id
        self.track_id = track_id
        # 车辆属性（由 VehicleAttributes 模块填充）
        self.color: str = ""
        self.plate: str = ""
        self.brand: str = ""

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


class VehicleDetector:
    """使用 YOLOv8 进行车辆检测和追踪。"""

    def __init__(self, config: dict):
        model_cfg = config.get("model", {})
        model_name = model_cfg.get("name", "yolov8n.pt")
        self.conf_threshold = model_cfg.get("confidence_threshold", 0.5)
        self.vehicle_classes = model_cfg.get("vehicle_classes", DEFAULT_VEHICLE_CLASSES)
        self.model = YOLO(model_name)

    def detect_and_track(self, frame: np.ndarray) -> list[Detection]:
        """对单帧进行检测和追踪，返回检测结果列表。"""
        results = self.model.track(
            frame,
            conf=self.conf_threshold,
            classes=self.vehicle_classes,
            persist=True,
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                track_id = int(box.id[0]) if box.id is not None else None
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls,
                    track_id=track_id,
                ))
        return detections
