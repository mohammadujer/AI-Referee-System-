"""
src/pipeline.py
---------------
Main Processing Pipeline.

This module ties everything together:
  Video → Frames → Detect → Track → Decide → Annotate → Output Video

This is the central orchestrator that you call from both the command-line
script and the Streamlit web app.
"""

import cv2
import os
import time
import yaml
import numpy as np
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from collections import deque

from src.detector import FootballDetector
from src.tracker import FootballTracker
from src.decision_engine import RefereeDecisionEngine, FieldConfig, EventType
from src.visualizer import FrameVisualizer


class ProcessingProgress:
    """Simple container to communicate processing progress to a UI."""
    def __init__(self):
        self.total_frames: int = 0
        self.processed_frames: int = 0
        self.fps: float = 0.0
        self.status: str = "idle"
        self.error: Optional[str] = None

    @property
    def progress(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.processed_frames / self.total_frames


class FootballPipeline:
    """
    End-to-end pipeline: video file → annotated output video.

    Connects Detector → Tracker → DecisionEngine → Visualizer.

    Usage:
        pipeline = FootballPipeline("config/settings.yaml")
        result = pipeline.process_video("match.mp4", "output/result.mp4")
        print(result["summary"])
    """

    def __init__(self, config_path: str = "config/settings.yaml"):
        # Load configuration
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        model_cfg = self.cfg["model"]
        track_cfg = self.cfg["tracking"]
        field_cfg = self.cfg["field"]
        out_cfg = self.cfg["output"]

        # Initialize detector
        self.detector = FootballDetector(
            weights_path=model_cfg["weights"],
            conf_threshold=model_cfg["confidence_threshold"],
            iou_threshold=model_cfg["iou_threshold"]
        )

        # Initialize tracker
        self.tracker = FootballTracker(
            track_high_thresh=track_cfg["track_high_thresh"],
            track_low_thresh=track_cfg["track_low_thresh"],
            new_track_thresh=track_cfg["new_track_thresh"],
            track_buffer=track_cfg["track_buffer"],
            match_thresh=track_cfg["match_thresh"],
            trail_length=out_cfg["track_trail_length"]
        )

        # Field geometry
        self.field = FieldConfig(
            frame_width=field_cfg["width_px"],
            frame_height=field_cfg["height_px"],
            left_goal_x=field_cfg["left_goal_x"],
            right_goal_x=field_cfg["right_goal_x"],
            goal_top_y=field_cfg["goal_top_y"],
            goal_bottom_y=field_cfg["goal_bottom_y"],
            field_margin=field_cfg["field_margin"]
        )

        # Decision engine
        dec_cfg = self.cfg["decisions"]
        self.engine = RefereeDecisionEngine(
            field=self.field,
            goal_confirmation_frames=dec_cfg["goal_confirmation_frames"],
            out_confirmation_frames=dec_cfg["out_confirmation_frames"]
        )

        # Visualizer
        self.visualizer = FrameVisualizer(
            field=self.field,
            show_bbox=out_cfg["draw_bboxes"],
            show_trails=out_cfg["draw_tracks"],
            show_field_lines=out_cfg["draw_field_lines"]
        )

        self.min_ball_conf = dec_cfg["min_ball_confidence"]
        self.progress = ProcessingProgress()

    def process_video(self,
                      input_path: str,
                      output_path: str,
                      progress_callback: Optional[Callable] = None,
                      max_frames: Optional[int] = None) -> Dict[str, Any]:
        """
        Process a football video end-to-end.

        Args:
            input_path: Path to the input video file
            output_path: Where to save the annotated output video
            progress_callback: Optional function called each frame with
                               (frames_done, total_frames, fps)
            max_frames: Stop after this many frames (useful for testing)

        Returns:
            Dict with "summary", "output_path", "processing_time_secs"
        """
        # Reset state for new video
        self.tracker.reset()
        self.engine = RefereeDecisionEngine(
            field=self.field,
            goal_confirmation_frames=self.cfg["decisions"]["goal_confirmation_frames"],
            out_confirmation_frames=self.cfg["decisions"]["out_confirmation_frames"]
        )
        self.progress = ProcessingProgress()
        self.progress.status = "opening"

        # Open input video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        # Get video metadata
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Update field config to match actual video resolution
        self.field.frame_width = frame_w
        self.field.frame_height = frame_h

        self.progress.total_frames = total_frames
        self.progress.status = "processing"

        # Ensure output directory exists
        os.makedirs(Path(output_path).parent, exist_ok=True)

        # Set up output video writer
        fourcc = cv2.VideoWriter_fourcc(*self.cfg["video"]["output_codec"])
        out_fps = self.cfg["video"]["output_fps"] or orig_fps
        writer = cv2.VideoWriter(output_path, fourcc, out_fps, (frame_w, frame_h))

        start_time = time.time()
        frame_idx = 0
        fps_window = deque(maxlen=30)  # Rolling FPS estimate over 30 frames
        last_time = time.time()

        print(f"[Pipeline] Processing: {input_path}")
        print(f"[Pipeline] Resolution: {frame_w}x{frame_h} @ {orig_fps:.1f} fps")
        print(f"[Pipeline] Total frames: {total_frames}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break  # End of video

                if max_frames and frame_idx >= max_frames:
                    break

                # ── STEP 1: Detect objects in this frame ──────────────────
                detections = self.detector.detect(frame)

                # ── STEP 2: Track objects across frames ───────────────────
                tracked_detections = self.tracker.update(detections)

                # ── STEP 3: Get ball position for decision engine ──────────
                ball = self.detector.get_ball(tracked_detections,
                                              min_conf=self.min_ball_conf)
                ball_pos = ball.center if ball else None
                ball_conf = ball.confidence if ball else 0.0

                # ── STEP 4: Run rule-based decision logic ─────────────────
                decision = self.engine.process_frame(frame_idx, ball_pos, ball_conf)

                # ── STEP 5: Get ball trail for trajectory visualization ────
                trails = {}
                for det in tracked_detections:
                    if det.track_id is not None:
                        trails[det.track_id] = self.tracker.get_trail(det.track_id)

                # ── STEP 6: Draw everything onto the frame ────────────────
                annotated = self.visualizer.draw_frame(
                    frame=frame,
                    detections=tracked_detections,
                    trails=trails,
                    decision=decision,
                    frame_number=frame_idx
                )

                # ── STEP 7: Write annotated frame to output video ─────────
                writer.write(annotated)

                # ── Update progress ───────────────────────────────────────
                frame_idx += 1
                now = time.time()
                fps_window.append(1.0 / max(now - last_time, 1e-6))
                last_time = now
                current_fps = sum(fps_window) / len(fps_window)

                self.progress.processed_frames = frame_idx
                self.progress.fps = current_fps

                # Log progress every 50 frames
                if frame_idx % 50 == 0:
                    pct = (frame_idx / total_frames * 100) if total_frames else 0
                    print(f"[Pipeline] {frame_idx}/{total_frames} "
                          f"({pct:.1f}%) @ {current_fps:.1f} fps")

                # Call progress callback if provided (used by Streamlit)
                if progress_callback:
                    progress_callback(frame_idx, total_frames, current_fps)

                # Log events
                if decision.event != EventType.NONE:
                    print(f"[Decision] Frame {frame_idx}: {decision.message}")

        finally:
            cap.release()
            writer.release()

        total_time = time.time() - start_time
        self.progress.status = "done"

        summary = self.engine.get_summary()
        result = {
            "output_path": output_path,
            "total_frames": frame_idx,
            "processing_time_secs": round(total_time, 2),
            "avg_fps": round(frame_idx / total_time, 1) if total_time > 0 else 0,
            "summary": summary
        }

        print(f"[Pipeline] Done in {total_time:.1f}s | "
              f"Avg {result['avg_fps']} fps | "
              f"Decisions: {summary['total_decisions']}")

        return result

    @staticmethod
    def get_video_info(video_path: str) -> Dict[str, Any]:
        """Quick utility to get metadata about a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": "Cannot open video"}
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_secs": cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1)
        }
        cap.release()
        return info
