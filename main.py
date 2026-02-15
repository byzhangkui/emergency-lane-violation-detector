"""应急车道违规占用检测系统 - 主程序入口"""

import argparse
import json
import sys
import time

import cv2

from src.event_recorder import EventRecorder
from src.lane_detector import LaneDetector
from src.timestamp_ocr import TimestampOCR
from src.vehicle_attributes import BrandClassifier, PlateRecognizer, recognize_color
from src.vehicle_detector import VehicleDetector
from src.violation_detector import ViolationDetector
from src.visualizer import Visualizer


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_video(video_path: str, config: dict, show: bool = True) -> None:
    """处理视频文件，执行完整的检测流程。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: cannot open video '{video_path}'")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FRAME_COUNT) and cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path}")
    print(f"Resolution: {w}x{h}, FPS: {fps:.1f}, Frames: {total_frames}")

    lane_detector = LaneDetector(config)
    vehicle_detector = VehicleDetector(config)
    violation_detector = ViolationDetector(config)
    plate_recognizer = PlateRecognizer(config)
    brand_classifier = BrandClassifier(config)
    timestamp_ocr = TimestampOCR(config)
    visualizer = Visualizer()
    recorder = EventRecorder(config)

    # 输出视频
    out_path = config.get("output", {}).get("output_dir", "output") + "/result.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_idx = 0
    violation_count = 0

    print("Processing...")
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps

        # 1. 提取视频 OSD 时间戳
        video_ts = timestamp_ocr.extract(frame)

        # 2. 检测应急车道区域
        emergency_zone = lane_detector.detect(frame)

        # 3. 检测和跟踪车辆
        detections = vehicle_detector.detect_and_track(frame)

        # 4. 识别车辆属性（颜色、车牌、品牌）
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            crop = frame[y1:y2, x1:x2]
            det.color = recognize_color(crop)
            det.plate = plate_recognizer.recognize(crop)
            det.brand = brand_classifier.classify(crop, det.class_id)

        # 5. 判定违规
        new_violations = violation_detector.update(
            detections, emergency_zone, frame_idx, timestamp, frame,
            video_timestamp=video_ts,
        )

        # 6. 保存新违规截图
        for event in new_violations:
            violation_count += 1
            screenshot_path = recorder.save_screenshot(event, violation_count)
            if screenshot_path:
                plate_info = f" Plate:{event.vehicle_plate}" if event.vehicle_plate else ""
                ts_info = f" @{event.video_timestamp}" if event.video_timestamp else ""
                print(f"  [!] Violation #{violation_count}: "
                      f"Track {event.track_id} "
                      f"{event.vehicle_color} {event.vehicle_brand}"
                      f"{plate_info}{ts_info} "
                      f"frame {event.start_frame} -> {screenshot_path}")

        # 7. 可视化
        stats = {
            "frame_idx": frame_idx,
            "vehicle_count": len(detections),
            "total_violations": violation_count,
            "active_violations": len(violation_detector.active_violation_ids),
            "video_timestamp": video_ts,
        }
        vis_frame = visualizer.draw(
            frame, detections, emergency_zone,
            violation_detector.active_violation_ids, stats
        )
        out_writer.write(vis_frame)

        if show:
            cv2.imshow("Emergency Lane Violation Detector", vis_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("User quit.")
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            elapsed = time.time() - t_start
            pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
            print(f"  Progress: {frame_idx}/{total_frames} "
                  f"({pct:.1f}%) - {elapsed:.1f}s elapsed")

    cap.release()
    out_writer.release()
    if show:
        cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(f"\nDone. Processed {frame_idx} frames in {elapsed:.1f}s "
          f"({frame_idx / elapsed:.1f} FPS)")

    # 6. 保存违规片段
    all_violations = violation_detector.get_all_violations()
    print(f"Total violations detected: {len(all_violations)}")

    for i, event in enumerate(all_violations, 1):
        clip_path = recorder.save_clip(event, i, video_path, fps)
        if clip_path:
            print(f"  Clip saved: {clip_path}")

    # 7. 生成报告
    report_path = recorder.generate_report(all_violations, video_path)
    print(f"Report saved: {report_path}")
    print(f"Result video: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="应急车道违规占用检测系统"
    )
    parser.add_argument(
        "video", help="输入视频文件路径"
    )
    parser.add_argument(
        "-c", "--config",
        default="config/default.json",
        help="配置文件路径 (default: config/default.json)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="不显示实时检测画面",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    process_video(args.video, config, show=not args.no_show)


if __name__ == "__main__":
    main()
