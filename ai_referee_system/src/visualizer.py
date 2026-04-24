"""
src/visualizer.py
-----------------
Frame Annotation and Visualization.

This module draws all detections, tracking trails, field overlays,
and decision banners onto video frames.

All drawing is done with OpenCV (cv2). Colors are in BGR format
(Blue, Green, Red) — note: OpenCV uses BGR, not RGB!
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict
from collections import deque

from src.detector import Detection
from src.decision_engine import Decision, EventType, FieldConfig


# Color palette in BGR (Blue, Green, Red)
COLORS = {
    "ball":       (0,   220, 255),   # Cyan-yellow
    "player":     (255, 140,  0),    # Blue-orange
    "referee":    (0,   255, 60),    # Green
    "goalkeeper": (0,   80,  255),   # Red
    "unknown":    (200, 200, 200),   # Gray
    "trail":      (0,   200, 255),   # Ball trail color
    "goal_line":  (0,   255, 0),     # Green goal lines
    "out_line":   (0,   165, 255),   # Orange boundary lines
    "banner_goal": (0,  200, 50),    # Green background for GOAL banner
    "banner_out":  (0,   80, 230),   # Orange background for OUT banner
}


class FrameVisualizer:
    """
    Draws detections, tracks, trails, field geometry, and decision overlays
    onto video frames.

    Usage:
        viz = FrameVisualizer(field_config)
        annotated = viz.draw_frame(frame, detections, trails, current_decision)
    """

    def __init__(self,
                 field: FieldConfig,
                 show_bbox: bool = True,
                 show_trails: bool = True,
                 show_field_lines: bool = True,
                 show_confidence: bool = True,
                 font_scale: float = 0.55):
        self.field = field
        self.show_bbox = show_bbox
        self.show_trails = show_trails
        self.show_field_lines = show_field_lines
        self.show_confidence = show_confidence
        self.font_scale = font_scale
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # Decision banner stays visible for this many frames
        self.banner_duration = 60
        self._current_banner: Optional[Decision] = None
        self._banner_frame_start: int = 0
        self._frame_count: int = 0

    def draw_frame(self,
                   frame: np.ndarray,
                   detections: List[Detection],
                   trails: Dict[int, List[Tuple[int, int]]],
                   decision: Optional[Decision] = None,
                   frame_number: int = 0) -> np.ndarray:
        """
        Main drawing function. Returns annotated frame (copy of input).

        Args:
            frame: BGR numpy array
            detections: Tracked detections for this frame
            trails: Dict mapping track_id -> list of (x,y) positions
            decision: Current decision to display (or None)
            frame_number: Current frame index for timing calculations
        """
        self._frame_count = frame_number
        canvas = frame.copy()

        # Layer 1: Field lines (drawn first so they're behind everything)
        if self.show_field_lines:
            canvas = self._draw_field_overlay(canvas)

        # Layer 2: Ball trajectory trail
        if self.show_trails:
            for det in detections:
                if det.class_id == 0 and det.track_id is not None:  # Ball
                    trail = trails.get(det.track_id, [])
                    canvas = self._draw_trail(canvas, trail)

        # Layer 3: Bounding boxes and labels
        if self.show_bbox:
            for det in detections:
                canvas = self._draw_detection(canvas, det)

        # Layer 4: Decision banner
        if decision and decision.event != EventType.NONE:
            self._current_banner = decision
            self._banner_frame_start = frame_number

        if self._current_banner:
            frames_elapsed = frame_number - self._banner_frame_start
            if frames_elapsed < self.banner_duration:
                canvas = self._draw_decision_banner(canvas, self._current_banner,
                                                    frames_elapsed)
            else:
                self._current_banner = None

        # Layer 5: HUD (frame counter, detection count)
        canvas = self._draw_hud(canvas, detections, frame_number)

        return canvas

    def _draw_detection(self, frame: np.ndarray, det: Detection) -> np.ndarray:
        """Draw a single detection bounding box with label."""
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        color = COLORS.get(det.class_name, COLORS["unknown"])

        # Bounding box
        thickness = 3 if det.class_id == 0 else 2  # Thicker for ball
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label text
        label_parts = [det.class_name.upper()]
        if det.track_id is not None:
            label_parts.append(f"#{det.track_id}")
        if self.show_confidence:
            label_parts.append(f"{det.confidence:.2f}")
        label = " ".join(label_parts)

        # Label background pill
        (tw, th), baseline = cv2.getTextSize(
            label, self.font, self.font_scale, 1)
        label_y = max(y1 - 6, th + 8)
        cv2.rectangle(frame,
                      (x1, label_y - th - 6),
                      (x1 + tw + 8, label_y + baseline - 2),
                      color, -1)  # Filled rectangle

        # Label text (white for readability)
        cv2.putText(frame, label,
                    (x1 + 4, label_y - 2),
                    self.font, self.font_scale, (255, 255, 255), 1,
                    cv2.LINE_AA)

        # Special: draw a dot at ball center
        if det.class_id == 0:
            cx, cy = det.center
            cv2.circle(frame, (cx, cy), 5, color, -1)

        return frame

    def _draw_trail(self, frame: np.ndarray,
                    trail: List[Tuple[int, int]]) -> np.ndarray:
        """
        Draw the ball's trajectory as a fading line.
        The trail fades from transparent (oldest) to opaque (newest).
        """
        if len(trail) < 2:
            return frame

        for i in range(1, len(trail)):
            # Fade factor: older points are more transparent
            alpha = i / len(trail)
            thickness = max(1, int(3 * alpha))

            # Color fades from gray to cyan
            r = int(COLORS["trail"][0] * alpha)
            g = int(COLORS["trail"][1] * alpha)
            b = int(COLORS["trail"][2] * alpha)

            cv2.line(frame, trail[i-1], trail[i], (r, g, b), thickness,
                     cv2.LINE_AA)

        return frame

    def _draw_field_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw goal lines and field boundary indicators."""
        f = self.field
        h = frame.shape[0]

        # Left goal line (dashed vertical)
        self._draw_dashed_line(frame,
                               (f.left_goal_x, 0),
                               (f.left_goal_x, h),
                               COLORS["goal_line"], 2, dash_length=12)

        # Right goal line (dashed vertical)
        self._draw_dashed_line(frame,
                               (f.right_goal_x, 0),
                               (f.right_goal_x, h),
                               COLORS["goal_line"], 2, dash_length=12)

        # Goal area rectangles (left and right)
        for goal_x, direction in [(f.left_goal_x, -1), (f.right_goal_x, 1)]:
            pts = np.array([
                [goal_x, f.goal_top_y],
                [goal_x + direction * 40, f.goal_top_y],
                [goal_x + direction * 40, f.goal_bottom_y],
                [goal_x, f.goal_bottom_y],
            ], np.int32)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
            cv2.polylines(frame, [pts], True, COLORS["goal_line"], 1)

        return frame

    def _draw_dashed_line(self, frame, pt1, pt2, color, thickness, dash_length=10):
        """Draw a dashed line between two points."""
        x1, y1 = pt1
        x2, y2 = pt2
        dist = int(((x2-x1)**2 + (y2-y1)**2) ** 0.5)
        if dist == 0:
            return
        dx = (x2 - x1) / dist
        dy = (y2 - y1) / dist
        i = 0
        while i < dist:
            x_start = int(x1 + dx * i)
            y_start = int(y1 + dy * i)
            x_end = int(x1 + dx * min(i + dash_length, dist))
            y_end = int(y1 + dy * min(i + dash_length, dist))
            cv2.line(frame, (x_start, y_start), (x_end, y_end),
                     color, thickness, cv2.LINE_AA)
            i += dash_length * 2

    def _draw_decision_banner(self, frame: np.ndarray,
                               decision: Decision,
                               frames_elapsed: int) -> np.ndarray:
        """
        Draw a large decision overlay banner at the top of the frame.
        The banner fades in during the first 10 frames.
        """
        h, w = frame.shape[:2]

        # Fade-in effect
        alpha = min(1.0, frames_elapsed / 10) * 0.85

        # Choose color based on event type
        is_goal = decision.event in (EventType.GOAL_LEFT, EventType.GOAL_RIGHT)
        bg_color = COLORS["banner_goal"] if is_goal else COLORS["banner_out"]

        # Semi-transparent banner
        overlay = frame.copy()
        banner_height = 80
        cv2.rectangle(overlay, (0, 0), (w, banner_height), bg_color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Main decision text
        text = decision.message
        font_scale_big = 1.6
        thickness = 3
        (tw, th), _ = cv2.getTextSize(text, self.font, font_scale_big, thickness)
        tx = (w - tw) // 2
        ty = banner_height // 2 + th // 2

        # Text shadow for readability
        cv2.putText(frame, text, (tx+2, ty+2), self.font,
                    font_scale_big, (0, 0, 0), thickness+2, cv2.LINE_AA)
        cv2.putText(frame, text, (tx, ty), self.font,
                    font_scale_big, (255, 255, 255), thickness, cv2.LINE_AA)

        # Frame number below
        sub = f"Frame {decision.frame_number} | Conf: {decision.confidence:.2f}"
        cv2.putText(frame, sub, (tx + 10, ty + 22), self.font,
                    0.45, (220, 220, 220), 1, cv2.LINE_AA)

        return frame

    def _draw_hud(self, frame: np.ndarray,
                  detections: List[Detection],
                  frame_number: int) -> np.ndarray:
        """Draw the small heads-up display in the bottom-left corner."""
        h, w = frame.shape[:2]
        n_players = sum(1 for d in detections if d.class_id in (1, 3))
        n_balls = sum(1 for d in detections if d.class_id == 0)
        n_refs = sum(1 for d in detections if d.class_id == 2)

        lines = [
            f"Frame: {frame_number}",
            f"Players: {n_players}  Ball: {n_balls}  Ref: {n_refs}",
        ]

        y_start = h - 50
        for i, line in enumerate(lines):
            y = y_start + i * 20
            cv2.putText(frame, line, (10, y), self.font, 0.45,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (10, y), self.font, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

        return frame
