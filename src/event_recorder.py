"""违规事件记录与统计模块"""

import csv
import json
import os
from datetime import datetime

import cv2
import numpy as np

from .violation_detector import ViolationEvent


class EventRecorder:
    """保存违规截图、视频片段并生成统计报告。"""

    def __init__(self, config: dict):
        output_cfg = config.get("output", {})
        self.output_dir = output_cfg.get("output_dir", "output")
        self.save_clips = output_cfg.get("save_clips", True)
        self.clip_padding = output_cfg.get("clip_padding_seconds", 3)
        self.save_screenshots = output_cfg.get("save_screenshots", True)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "screenshots"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "clips"), exist_ok=True)

    def save_screenshot(self, event: ViolationEvent, index: int) -> str | None:
        """保存违规截图，返回文件路径。"""
        if not self.save_screenshots or event.screenshot is None:
            return None

        filename = f"violation_{index:04d}_track{event.track_id}_frame{event.start_frame}.jpg"
        path = os.path.join(self.output_dir, "screenshots", filename)

        frame = event.screenshot.copy()
        if event.bbox_at_start:
            x1, y1, x2, y2 = event.bbox_at_start
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

            # 标注违规信息及车辆属性
            info_lines = [f"VIOLATION #{index} (ID:{event.track_id})"]
            if event.vehicle_color:
                info_lines.append(f"Color: {event.vehicle_color}")
            if event.vehicle_plate:
                info_lines.append(f"Plate: {event.vehicle_plate}")
            if event.vehicle_brand:
                info_lines.append(f"Brand: {event.vehicle_brand}")
            if event.video_timestamp:
                info_lines.append(f"Time: {event.video_timestamp}")

            for li, line in enumerate(info_lines):
                cv2.putText(
                    frame, line,
                    (x1, y1 - 10 - li * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                )

        cv2.imwrite(path, frame)
        return path

    def save_clip(
        self,
        event: ViolationEvent,
        index: int,
        video_path: str,
        fps: float,
    ) -> str | None:
        """从原始视频中截取违规片段。"""
        if not self.save_clips or event.start_frame is None:
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        pad_frames = int(self.clip_padding * fps)
        start = max(0, event.start_frame - pad_frames)
        end_frame = event.end_frame if event.end_frame else event.start_frame + pad_frames
        end = min(total_frames, end_frame + pad_frames)

        filename = f"violation_{index:04d}_track{event.track_id}.mp4"
        path = os.path.join(self.output_dir, "clips", filename)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(end - start):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)

        writer.release()
        cap.release()
        return path

    def generate_report(self, events: list[ViolationEvent], video_path: str) -> str:
        """生成违规统计报告（JSON + CSV）。"""
        report = {
            "video_source": video_path,
            "generated_at": datetime.now().isoformat(),
            "total_violations": len(events),
            "violations": [],
        }

        csv_path = os.path.join(self.output_dir, "report.csv")
        json_path = os.path.join(self.output_dir, "report.json")

        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "序号", "追踪ID", "车辆颜色", "车牌号", "车辆品牌",
                "视频时间", "起始帧", "结束帧",
                "起始时间(s)", "结束时间(s)", "持续时间(s)",
            ])

            for i, event in enumerate(events, 1):
                duration = None
                if event.end_time is not None and event.start_time is not None:
                    duration = round(event.end_time - event.start_time, 2)

                entry = {
                    "index": i,
                    "track_id": event.track_id,
                    "vehicle_color": event.vehicle_color,
                    "vehicle_plate": event.vehicle_plate,
                    "vehicle_brand": event.vehicle_brand,
                    "video_timestamp": event.video_timestamp,
                    "start_frame": event.start_frame,
                    "end_frame": event.end_frame,
                    "start_time": round(event.start_time, 2),
                    "end_time": round(event.end_time, 2) if event.end_time else None,
                    "duration_seconds": duration,
                }
                report["violations"].append(entry)

                writer.writerow([
                    i, event.track_id,
                    event.vehicle_color, event.vehicle_plate,
                    event.vehicle_brand, event.video_timestamp,
                    event.start_frame, event.end_frame,
                    round(event.start_time, 2),
                    round(event.end_time, 2) if event.end_time else "N/A",
                    duration if duration else "N/A",
                ])

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return json_path
