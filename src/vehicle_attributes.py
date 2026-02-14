"""车辆属性识别模块：颜色、车牌号、品牌"""

import cv2
import numpy as np


# ──────────────────────── 颜色识别 ────────────────────────

# HSV 色域阈值表 (H_low, H_high, S_low, V_low) → 颜色名
_COLOR_RANGES = [
    ((0, 10), (50, 255), (50, 255), "红"),
    ((170, 180), (50, 255), (50, 255), "红"),
    ((10, 25), (50, 255), (50, 255), "橙"),
    ((25, 35), (50, 255), (50, 255), "黄"),
    ((35, 85), (50, 255), (50, 255), "绿"),
    ((85, 125), (50, 255), (50, 255), "蓝"),
    ((125, 170), (50, 255), (50, 255), "紫"),
]


def recognize_color(image: np.ndarray) -> str:
    """识别车辆主体颜色。

    对车辆裁剪区域的中心部分进行 HSV 分析，排除车窗和边缘干扰。
    """
    if image is None or image.size == 0:
        return "未知"

    h, w = image.shape[:2]
    # 取中间区域（排除车窗和底盘）
    y1, y2 = int(h * 0.25), int(h * 0.75)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return "未知"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # 先判断黑 / 白 / 灰（低饱和度区域）
    mean_s = float(np.mean(s_ch))
    mean_v = float(np.mean(v_ch))

    if mean_s < 40:
        if mean_v < 60:
            return "黑"
        if mean_v > 180:
            return "白"
        return "灰"

    # 按像素投票统计主色
    votes: dict[str, int] = {}
    for (h_lo, h_hi), (s_lo, s_hi), (v_lo, v_hi), name in _COLOR_RANGES:
        mask = cv2.inRange(hsv, np.array([h_lo, s_lo, v_lo]),
                           np.array([h_hi, s_hi, v_hi]))
        count = int(cv2.countNonZero(mask))
        votes[name] = votes.get(name, 0) + count

    if not votes or max(votes.values()) == 0:
        return "未知"

    return max(votes, key=votes.get)


# ──────────────────────── 车牌识别 ────────────────────────

def _preprocess_plate_region(gray: np.ndarray) -> np.ndarray:
    """对灰度车牌区域做增强，便于 OCR。"""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(blur)


def _find_plate_candidates(image: np.ndarray) -> list[np.ndarray]:
    """基于蓝色/绿色区域和长宽比筛选车牌候选区。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    candidates = []

    # 蓝底车牌
    blue_mask = cv2.inRange(hsv, np.array([100, 80, 80]),
                            np.array([130, 255, 255]))
    # 绿底新能源车牌
    green_mask = cv2.inRange(hsv, np.array([35, 80, 80]),
                             np.array([85, 255, 255]))

    for mask in (blue_mask, green_mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect = cw / ch if ch > 0 else 0
            # 中国车牌长宽比约 3.1:1，留有余量
            if 2.0 < aspect < 6.0 and cw > 60 and ch > 15:
                candidates.append(image[y:y + ch, x:x + cw])

    return candidates


class PlateRecognizer:
    """车牌识别器，使用 EasyOCR。"""

    def __init__(self, config: dict):
        plate_cfg = config.get("plate", {})
        self.enabled = plate_cfg.get("enabled", True)
        self._reader = None  # 延迟初始化

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["ch_sim", "en"], gpu=True)
        return self._reader

    def recognize(self, vehicle_crop: np.ndarray) -> str:
        """对车辆裁剪图识别车牌号。"""
        if not self.enabled or vehicle_crop is None or vehicle_crop.size == 0:
            return ""

        # 只取车辆下半部分查找车牌
        h = vehicle_crop.shape[0]
        lower_half = vehicle_crop[h // 2:, :]

        candidates = _find_plate_candidates(lower_half)
        if not candidates:
            # 没有明确候选区时，对下半部分整体 OCR
            candidates = [lower_half]

        reader = self._get_reader()
        for crop in candidates:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            processed = _preprocess_plate_region(gray)
            results = reader.readtext(processed, detail=1, paragraph=False)
            for _, text, conf in results:
                text = text.replace(" ", "").upper()
                # 简单校验：中国车牌至少 7 个字符
                if len(text) >= 7 and conf > 0.3:
                    return text

        return ""


# ──────────────────────── 品牌识别 ────────────────────────

class BrandClassifier:
    """车辆品牌分类器。

    支持加载自定义分类模型（ONNX 格式）。
    若无模型文件，则回退到基于 YOLO class_id 的粗分类。
    """

    # class_id → 粗略类型映射（COCO）
    _FALLBACK_MAP = {2: "小型轿车", 3: "摩托车", 5: "公交车/大巴", 7: "货车/卡车"}

    def __init__(self, config: dict):
        brand_cfg = config.get("brand", {})
        self.enabled = brand_cfg.get("enabled", True)
        model_path = brand_cfg.get("model_path", "")
        self.labels: list[str] = brand_cfg.get("labels", [])
        self._net = None

        if model_path:
            try:
                self._net = cv2.dnn.readNetFromONNX(model_path)
            except Exception:
                self._net = None

    def classify(self, vehicle_crop: np.ndarray, class_id: int) -> str:
        """返回品牌名称字符串。"""
        if not self.enabled:
            return ""

        if self._net is not None and vehicle_crop is not None and vehicle_crop.size > 0:
            return self._classify_with_model(vehicle_crop)

        return self._FALLBACK_MAP.get(class_id, "未知车型")

    def _classify_with_model(self, crop: np.ndarray) -> str:
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 255, (224, 224),
                                     swapRB=True, crop=True)
        self._net.setInput(blob)
        out = self._net.forward()
        idx = int(np.argmax(out))
        if idx < len(self.labels):
            return self.labels[idx]
        return f"class_{idx}"
