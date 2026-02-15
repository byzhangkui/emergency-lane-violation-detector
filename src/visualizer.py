"""可视化检测结果模块"""

import cv2
import numpy as np

from .vehicle_detector import Detection


# COCO 车辆类别名称
CLASS_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}


class Visualizer:
    """在视频帧上绘制检测结果、应急车道区域和违规标记。"""

    ZONE_COLOR = (0, 255, 255)      # 黄色 - 应急车道区域
    NORMAL_COLOR = (0, 255, 0)      # 绿色 - 正常车辆
    VIOLATION_COLOR = (0, 0, 255)   # 红色 - 违规车辆
    TEXT_COLOR = (255, 255, 255)    # 白色 - 文字

    def draw(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        emergency_zone: np.ndarray | None,
        violation_ids: set[int],
        stats: dict,
    ) -> np.ndarray:
        """在帧上绘制所有可视化信息。"""
        output = frame.copy()

        if emergency_zone is not None:
            self._draw_zone(output, emergency_zone)

        for det in detections:
            is_violation = det.track_id in violation_ids
            self._draw_detection(output, det, is_violation)

        self._draw_stats(output, stats)
        return output

    def _draw_zone(self, frame: np.ndarray, zone: np.ndarray) -> None:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [zone], (0, 200, 255))
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        cv2.polylines(frame, [zone], True, self.ZONE_COLOR, 2)

    def _draw_detection(self, frame: np.ndarray, det: Detection,
                        is_violation: bool) -> None:
        x1, y1, x2, y2 = det.bbox
        color = self.VIOLATION_COLOR if is_violation else self.NORMAL_COLOR
        thickness = 3 if is_violation else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        class_name = CLASS_NAMES.get(det.class_id, "Vehicle")
        label = f"{class_name}"
        if det.track_id is not None:
            label += f" #{det.track_id}"
        if is_violation:
            label += " [VIOLATION]"

        # 构建多行标签：主标签 + 车辆属性
        lines = [label]
        attr_parts = []
        if det.color:
            attr_parts.append(det.color)
        if det.brand:
            attr_parts.append(det.brand)
        if attr_parts:
            lines.append(" | ".join(attr_parts))
        if det.plate:
            lines.append(det.plate)

        # 从 bbox 上方开始向上绘制各行
        line_y = y1
        for i, line_text in enumerate(reversed(lines)):
            (tw, th), _ = cv2.getTextSize(line_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, line_y - th - 8), (x1 + tw + 4, line_y),
                          color, -1)
            cv2.putText(frame, line_text, (x1 + 2, line_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.TEXT_COLOR, 1)
            line_y -= th + 10

    def _draw_stats(self, frame: np.ndarray, stats: dict) -> None:
        h, w = frame.shape[:2]
        lines = [
            f"Frame: {stats.get('frame_idx', 0)}",
            f"Vehicles: {stats.get('vehicle_count', 0)}",
            f"Violations: {stats.get('total_violations', 0)}",
            f"Active: {stats.get('active_violations', 0)}",
        ]
        video_ts = stats.get("video_timestamp", "")
        if video_ts:
            lines.insert(0, f"Time: {video_ts}")
        y = 30
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (10, y - th - 4), (20 + tw, y + 4), (0, 0, 0), -1)
            cv2.putText(frame, line, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.TEXT_COLOR, 2)
            y += th + 14
