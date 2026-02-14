"""车道线识别与应急车道区域划分模块"""

import cv2
import numpy as np


class LaneDetector:
    """检测车道线并划定应急车道区域。

    支持两种模式：
    1. 手动指定应急车道多边形区域（通过配置文件）
    2. 基于 Hough 变换自动检测车道线，推断最右侧车道为应急车道
    """

    def __init__(self, config: dict):
        lane_cfg = config.get("lane", {})
        self.use_auto_detect = lane_cfg.get("use_auto_detect", True)
        self.roi_y_start_ratio = lane_cfg.get("roi_y_start_ratio", 0.4)
        self.roi_y_end_ratio = lane_cfg.get("roi_y_end_ratio", 1.0)
        self.canny_low = lane_cfg.get("canny_low", 50)
        self.canny_high = lane_cfg.get("canny_high", 150)
        self.hough_threshold = lane_cfg.get("hough_threshold", 50)
        self.hough_min_line_length = lane_cfg.get("hough_min_line_length", 50)
        self.hough_max_line_gap = lane_cfg.get("hough_max_line_gap", 150)

        manual_region = lane_cfg.get("emergency_lane_region", [])
        if manual_region:
            self.emergency_zone = np.array(manual_region, dtype=np.int32)
        else:
            self.emergency_zone = None

        self._frame_shape = None

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        """检测应急车道区域，返回多边形顶点数组或 None。"""
        self._frame_shape = frame.shape
        if self.emergency_zone is not None:
            return self.emergency_zone
        if self.use_auto_detect:
            return self._auto_detect(frame)
        return None

    def _auto_detect(self, frame: np.ndarray) -> np.ndarray | None:
        h, w = frame.shape[:2]
        y_start = int(h * self.roi_y_start_ratio)
        y_end = int(h * self.roi_y_end_ratio)
        roi = frame[y_start:y_end, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.hough_min_line_length,
            maxLineGap=self.hough_max_line_gap,
        )

        if lines is None:
            return self._default_emergency_zone(h, w)

        right_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            # 右侧车道线斜率为正（图像坐标系 y 轴向下）
            if 0.3 < slope < 3.0:
                mid_x = (x1 + x2) / 2
                right_lines.append((mid_x, line[0]))

        if not right_lines:
            return self._default_emergency_zone(h, w)

        # 取最右侧的线作为应急车道左边界
        right_lines.sort(key=lambda t: t[0], reverse=True)
        best = right_lines[0][1]
        x1, y1, x2, y2 = best

        # 将 roi 坐标转换回原始帧坐标
        y1 += y_start
        y2 += y_start

        # 构建应急车道多边形（该线右侧到图像右边缘）
        zone = np.array([
            [x1, y1],
            [x2, y2],
            [w, y_end],
            [w, y_start],
        ], dtype=np.int32)
        return zone

    def _default_emergency_zone(self, h: int, w: int) -> np.ndarray:
        """当无法自动检测时，使用默认的右侧 20% 区域作为应急车道。"""
        y_start = int(h * self.roi_y_start_ratio)
        y_end = int(h * self.roi_y_end_ratio)
        x_start = int(w * 0.8)
        return np.array([
            [x_start, y_start],
            [x_start, y_end],
            [w, y_end],
            [w, y_start],
        ], dtype=np.int32)

    @staticmethod
    def point_in_zone(point: tuple[int, int], zone: np.ndarray) -> bool:
        """判断点是否在指定多边形区域内。"""
        result = cv2.pointPolygonTest(zone, (float(point[0]), float(point[1])), False)
        return result >= 0
