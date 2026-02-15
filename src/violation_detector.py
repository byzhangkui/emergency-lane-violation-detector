"""违规行为检测模块"""

from dataclasses import dataclass, field

import numpy as np

from .lane_detector import LaneDetector
from .vehicle_detector import Detection


@dataclass
class ViolationEvent:
    """记录一次违规事件。"""
    track_id: int
    start_frame: int
    end_frame: int | None = None
    start_time: float = 0.0
    end_time: float | None = None
    screenshot: np.ndarray | None = field(default=None, repr=False)
    bbox_at_start: tuple[int, int, int, int] | None = None
    # 车辆属性
    vehicle_color: str = ""
    vehicle_plate: str = ""
    vehicle_brand: str = ""
    # 视频 OSD 时间戳
    video_timestamp: str = ""

    @property
    def is_active(self) -> bool:
        return self.end_frame is None


class ViolationDetector:
    """判断车辆是否违规占用应急车道。

    逻辑：当某辆被追踪的车辆底部中心点连续 N 帧处于应急车道区域内，
    则判定为违规。
    """

    def __init__(self, config: dict):
        violation_cfg = config.get("violation", {})
        self.min_frames = violation_cfg.get("min_frames_in_lane", 15)

        # track_id -> 连续在应急车道内的帧数
        self._in_zone_counts: dict[int, int] = {}
        # track_id -> ViolationEvent（活跃的违规事件）
        self._active_violations: dict[int, ViolationEvent] = {}
        # 所有已完成的违规事件
        self.completed_violations: list[ViolationEvent] = []

    def update(
        self,
        detections: list[Detection],
        emergency_zone: np.ndarray | None,
        frame_idx: int,
        timestamp: float,
        frame: np.ndarray,
        video_timestamp: str = "",
    ) -> list[ViolationEvent]:
        """每帧调用一次，更新违规状态。返回当前帧新触发的违规事件列表。"""
        if emergency_zone is None:
            return []

        current_track_ids: set[int] = set()
        new_violations: list[ViolationEvent] = []

        for det in detections:
            if det.track_id is None:
                continue
            current_track_ids.add(det.track_id)

            # 使用 bbox 底部中心点进行判定
            x1, y1, x2, y2 = det.bbox
            bottom_center = ((x1 + x2) // 2, y2)

            if LaneDetector.point_in_zone(bottom_center, emergency_zone):
                self._in_zone_counts[det.track_id] = (
                    self._in_zone_counts.get(det.track_id, 0) + 1
                )

                if (self._in_zone_counts[det.track_id] >= self.min_frames
                        and det.track_id not in self._active_violations):
                    event = ViolationEvent(
                        track_id=det.track_id,
                        start_frame=frame_idx - self.min_frames + 1,
                        start_time=timestamp,
                        screenshot=frame.copy(),
                        bbox_at_start=det.bbox,
                        vehicle_color=det.color,
                        vehicle_plate=det.plate,
                        vehicle_brand=det.brand,
                        video_timestamp=video_timestamp,
                    )
                    self._active_violations[det.track_id] = event
                    new_violations.append(event)
            else:
                # 离开应急车道，重置计数并关闭事件
                self._in_zone_counts[det.track_id] = 0
                if det.track_id in self._active_violations:
                    event = self._active_violations.pop(det.track_id)
                    event.end_frame = frame_idx
                    event.end_time = timestamp
                    self.completed_violations.append(event)

        # 清理已消失的 track
        lost_ids = set(self._active_violations.keys()) - current_track_ids
        for tid in lost_ids:
            event = self._active_violations.pop(tid)
            event.end_frame = frame_idx
            event.end_time = timestamp
            self.completed_violations.append(event)
            self._in_zone_counts.pop(tid, None)

        return new_violations

    def get_all_violations(self) -> list[ViolationEvent]:
        """获取所有违规事件（包括仍在进行中的）。"""
        active = list(self._active_violations.values())
        return self.completed_violations + active

    @property
    def active_violation_ids(self) -> set[int]:
        return set(self._active_violations.keys())
