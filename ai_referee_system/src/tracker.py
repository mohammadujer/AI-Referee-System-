"""
src/tracker.py
--------------
Multi-Object Tracking using ByteTrack (via the `supervision` library).

What is tracking?
-----------------
Detection alone finds objects in each frame independently — the same player
might get ID=5 in frame 1 and ID=12 in frame 2. Tracking LINKS detections
across frames and gives each real-world object a consistent ID for the
entire video.

ByteTrack works by:
1. Matching high-confidence detections to existing tracks (Hungarian algorithm)
2. "Keeping alive" low-confidence detections using a buffer zone
3. Removing tracks that haven't been matched in N frames (track_buffer)

This gives us stable track IDs we can use for trajectory analysis.
"""

import numpy as np
from typing import List, Optional, Tuple, Dict
from collections import defaultdict, deque
import supervision as sv

from src.detector import Detection


class FootballTracker:
    """
    Wraps ByteTrack to assign consistent IDs to players and the ball
    across video frames.

    Usage:
        tracker = FootballTracker()
        for frame in video_frames:
            detections = detector.detect(frame)
            tracked = tracker.update(detections)
            for det in tracked:
                print(f"ID {det.track_id}: {det.class_name} at {det.center}")
    """

    def __init__(self,
                 track_high_thresh: float = 0.5,
                 track_low_thresh: float = 0.1,
                 new_track_thresh: float = 0.6,
                 track_buffer: int = 30,
                 match_thresh: float = 0.8,
                 trail_length: int = 25):
        """
        Args:
            track_high_thresh: Confidence threshold for "high quality" detections
            track_low_thresh: Minimum confidence to even consider for association
            new_track_thresh: Minimum confidence to START a new track
            track_buffer: Frames to keep a track alive when object disappears
            match_thresh: IOU threshold for matching detections to tracks
            trail_length: How many past positions to remember per track
        """
        # ByteTrack tracker from supervision
        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_high_thresh,
            lost_track_buffer=track_buffer,
            minimum_matching_threshold=match_thresh,
            minimum_consecutive_frames=1,
        )

        # Store position history for each track_id
        # deque with maxlen automatically drops old entries
        self.trails: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )
        self.trail_length = trail_length
        self.frame_count = 0

    def update(self, detections: List[Detection]) -> List[Detection]:
        """
        Update tracker with current frame's detections.

        Args:
            detections: List of Detection objects from FootballDetector

        Returns:
            Same detections with track_id field filled in.
            Detections that couldn't be tracked get track_id=None.
        """
        self.frame_count += 1

        if not detections:
            # Advance tracker even with empty frame (handles disappearances)
            empty = sv.Detections.empty()
            self.tracker.update_with_detections(empty)
            return []

        # Convert our Detection list to supervision's format
        sv_detections = self._to_sv_detections(detections)

        # Run ByteTrack update
        tracked_sv = self.tracker.update_with_detections(sv_detections)

        # Map track IDs back to our Detection objects
        tracked_detections = self._from_sv_detections(tracked_sv, detections)

        # Update position trails for each tracked object
        for det in tracked_detections:
            if det.track_id is not None:
                self.trails[det.track_id].append(det.center)

        return tracked_detections

    def get_trail(self, track_id: int) -> List[Tuple[int, int]]:
        """
        Get the position history (trail) for a specific track ID.

        Returns list of (x, y) tuples, oldest first.
        """
        return list(self.trails.get(track_id, []))

    def get_ball_trail(self, detections: List[Detection]) -> List[Tuple[int, int]]:
        """
        Convenience method: get the position trail for the ball.

        Finds the ball's track_id from current detections and returns its trail.
        """
        for det in detections:
            if det.class_id == 0 and det.track_id is not None:
                return self.get_trail(det.track_id)
        return []

    def _to_sv_detections(self, detections: List[Detection]) -> sv.Detections:
        """Convert our Detection list to supervision's Detections format."""
        if not detections:
            return sv.Detections.empty()

        bboxes = np.array([d.bbox for d in detections], dtype=np.float32)
        confidences = np.array([d.confidence for d in detections], dtype=np.float32)
        class_ids = np.array([d.class_id for d in detections], dtype=int)

        return sv.Detections(
            xyxy=bboxes,
            confidence=confidences,
            class_id=class_ids
        )

    def _from_sv_detections(self,
                             tracked: sv.Detections,
                             original: List[Detection]) -> List[Detection]:
        """
        Map track IDs from supervision back to our Detection objects.

        This works by matching bounding boxes between the tracked output
        and our original detection list.
        """
        result = []

        if tracked.tracker_id is None or len(tracked) == 0:
            return original  # No tracks assigned, return originals

        for i in range(len(tracked)):
            tracked_bbox = tracked.xyxy[i].tolist()
            track_id = int(tracked.tracker_id[i])
            cls_id = int(tracked.class_id[i])
            conf = float(tracked.confidence[i])
            cls_name = {0: "ball", 1: "player",
                        2: "referee", 3: "goalkeeper"}.get(cls_id, "unknown")

            det = Detection(
                bbox=tracked_bbox,
                confidence=conf,
                class_id=cls_id,
                class_name=cls_name,
                track_id=track_id
            )
            result.append(det)

        return result

    def reset(self):
        """Reset tracker state. Call this between different videos."""
        self.tracker.reset()
        self.trails.clear()
        self.frame_count = 0
