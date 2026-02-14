"""视频 OSD 时间戳提取模块

从监控视频画面上的 OSD（On-Screen Display）区域提取时间文字。
支持可配置的 ROI 区域（通常在画面顶部或底部）。
"""

import re
from datetime import datetime

import cv2
import numpy as np


# 匹配常见时间格式的正则
_DATETIME_PATTERNS = [
    # 2024-01-15 14:30:25
    re.compile(r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}\s+\d{1,2}:\d{2}:\d{2})"),
    # 2024/01/15 14:30:25
    re.compile(r"(\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}:\d{2})"),
    # 20240115 143025
    re.compile(r"(\d{8}\s*\d{6})"),
    # 2024年01月15日 14:30:25
    re.compile(r"(\d{4}年\d{1,2}月\d{1,2}日\s*\d{1,2}:\d{2}:\d{2})"),
]

_PARSE_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y%m%d %H%M%S",
    "%Y年%m月%d日 %H:%M:%S",
    "%Y年%m月%d日%H:%M:%S",
]


class TimestampOCR:
    """从视频帧 OSD 区域提取时间戳。"""

    def __init__(self, config: dict):
        ts_cfg = config.get("timestamp", {})
        self.enabled = ts_cfg.get("enabled", True)
        # ROI 以帧尺寸的比例表示 [x_start, y_start, x_end, y_end]
        self.roi_ratio = ts_cfg.get("roi_ratio", [0.0, 0.0, 1.0, 0.08])
        self.interval_frames = ts_cfg.get("ocr_interval_frames", 30)

        self._reader = None
        self._frame_counter = 0
        self._last_text = ""
        self._last_datetime: datetime | None = None

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["ch_sim", "en"], gpu=True)
        return self._reader

    def extract(self, frame: np.ndarray) -> str:
        """从帧中提取时间戳文本。

        为节省性能，每隔 interval_frames 帧才做一次 OCR，
        中间帧返回上次缓存结果。
        """
        if not self.enabled:
            return ""

        self._frame_counter += 1
        if self._frame_counter % self.interval_frames != 1 and self._last_text:
            return self._last_text

        h, w = frame.shape[:2]
        x1 = int(w * self.roi_ratio[0])
        y1 = int(h * self.roi_ratio[1])
        x2 = int(w * self.roi_ratio[2])
        y2 = int(h * self.roi_ratio[3])
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return self._last_text

        # 预处理：灰度 + 二值化增强白色文字
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        # 也尝试反色（适配黑色文字）
        inv = cv2.bitwise_not(binary)

        reader = self._get_reader()
        for img in (binary, inv, gray):
            results = reader.readtext(img, detail=1, paragraph=False)
            full_text = " ".join(t for _, t, _ in results)
            parsed = self._parse_datetime(full_text)
            if parsed:
                self._last_text = parsed
                return parsed

        return self._last_text

    @property
    def last_datetime(self) -> datetime | None:
        return self._last_datetime

    def _parse_datetime(self, text: str) -> str:
        """尝试从 OCR 文本中提取时间。"""
        for pat in _DATETIME_PATTERNS:
            m = pat.search(text)
            if m:
                raw = m.group(1).strip()
                for fmt in _PARSE_FORMATS:
                    try:
                        dt = datetime.strptime(raw, fmt)
                        self._last_datetime = dt
                        return dt.strftime("%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        continue
                # 正则匹配到了但解析不出来，直接返回原文
                return raw
        return ""
