"""
src/decision_engine.py
----------------------
Rule-Based Referee Decision Engine.

This module applies football rules to ball position data and makes
decisions like GOAL, OUT, CORNER, THROW-IN.

Design philosophy:
- Decisions require the ball to be in a triggering state for multiple
  consecutive frames (confirmation_frames). This prevents false positives
  from a single noisy detection.
- A cooldown period prevents the same event from being reported repeatedly.
- All state is tracked inside this class between frames.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List, Tuple, Dict


class EventType(Enum):
    """All possible referee decisions."""
    NONE = auto()
    GOAL_LEFT = auto()       # Ball crossed left goal line
    GOAL_RIGHT = auto()      # Ball crossed right goal line
    OUT_LEFT = auto()        # Ball out on the left side
    OUT_RIGHT = auto()       # Ball out on the right side
    OUT_TOP = auto()         # Ball out over the top boundary
    OUT_BOTTOM = auto()      # Ball out over the bottom boundary
    CORNER = auto()          # Ball out near corner (simplified)
    THROW_IN = auto()        # Ball out on the side (simplified)


@dataclass
class Decision:
    """
    A referee decision with metadata.

    Attributes:
        event: The type of event (GOAL, OUT, etc.)
        frame_number: The frame this decision was confirmed on
        ball_position: (x, y) of the ball when decision was made
        confidence: Ball detection confidence at decision time
        message: Human-readable decision string
    """
    event: EventType
    frame_number: int
    ball_position: Tuple[int, int]
    confidence: float
    message: str = ""

    def __post_init__(self):
        if not self.message:
            labels = {
                EventType.GOAL_LEFT: "⚽ GOAL! (Left)",
                EventType.GOAL_RIGHT: "⚽ GOAL! (Right)",
                EventType.OUT_LEFT: "🚩 OUT - Left Side",
                EventType.OUT_RIGHT: "🚩 OUT - Right Side",
                EventType.OUT_TOP: "🚩 OUT - Top",
                EventType.OUT_BOTTOM: "🚩 OUT - Bottom",
                EventType.CORNER: "🚩 CORNER KICK",
                EventType.THROW_IN: "🚩 THROW-IN",
                EventType.NONE: "",
            }
            self.message = labels.get(self.event, str(self.event))


class FieldConfig:
    """
    Holds the pixel-coordinate geometry of the football field.

    In a real system these coordinates are obtained by perspective
    calibration (homography). For this project we set them manually
    by inspecting the video frame.
    """

    def __init__(self,
                 frame_width: int = 1280,
                 frame_height: int = 720,
                 left_goal_x: int = 95,
                 right_goal_x: int = 1185,
                 goal_top_y: int = 290,
                 goal_bottom_y: int = 430,
                 field_margin: int = 30):
        """
        Args:
            frame_width/height: Resolution of the video frames
            left_goal_x: X-pixel of the left goal line (vertical line)
            right_goal_x: X-pixel of the right goal line
            goal_top_y: Y-pixel of the top of the goals
            goal_bottom_y: Y-pixel of the bottom of the goals
            field_margin: Pixel tolerance at field edges before OUT is called
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.left_goal_x = left_goal_x
        self.right_goal_x = right_goal_x
        self.goal_top_y = goal_top_y
        self.goal_bottom_y = goal_bottom_y
        self.field_margin = field_margin

    def ball_in_left_goal(self, bx: int, by: int) -> bool:
        """True if ball center is past the left goal line and within goal height."""
        return (bx < self.left_goal_x and
                self.goal_top_y <= by <= self.goal_bottom_y)

    def ball_in_right_goal(self, bx: int, by: int) -> bool:
        """True if ball center is past the right goal line and within goal height."""
        return (bx > self.right_goal_x and
                self.goal_top_y <= by <= self.goal_bottom_y)

    def ball_out_left(self, bx: int, by: int) -> bool:
        """Ball left the field on the left side (but not in goal)."""
        return (bx < self.field_margin and
                not self.ball_in_left_goal(bx, by))

    def ball_out_right(self, bx: int, by: int) -> bool:
        """Ball left the field on the right side (but not in goal)."""
        return (bx > self.frame_width - self.field_margin and
                not self.ball_in_right_goal(bx, by))

    def ball_out_top(self, bx: int, by: int) -> bool:
        return by < self.field_margin

    def ball_out_bottom(self, bx: int, by: int) -> bool:
        return by > self.frame_height - self.field_margin


class RefereeDecisionEngine:
    """
    Stateful rule engine that processes ball positions frame-by-frame
    and issues decisions when rules are triggered.

    The key idea: we don't trigger on a single frame — we require the
    ball to be in a triggering condition for `confirmation_frames`
    consecutive frames. After a decision is made, we enter a cooldown
    period to avoid duplicate events.

    Usage:
        field = FieldConfig(frame_width=1920, frame_height=1080,
                            left_goal_x=120, right_goal_x=1800, ...)
        engine = RefereeDecisionEngine(field)

        for frame_idx, ball_pos in enumerate(ball_positions):
            decision = engine.process_frame(frame_idx, ball_pos, ball_conf)
            if decision.event != EventType.NONE:
                print(decision.message)
    """

    def __init__(self,
                 field: FieldConfig,
                 goal_confirmation_frames: int = 5,
                 out_confirmation_frames: int = 3,
                 cooldown_frames: int = 60):
        """
        Args:
            field: FieldConfig with pixel-space field geometry
            goal_confirmation_frames: Frames ball must be in goal area
            out_confirmation_frames: Frames ball must be out of bounds
            cooldown_frames: Frames to wait before allowing next decision
        """
        self.field = field
        self.goal_conf_frames = goal_confirmation_frames
        self.out_conf_frames = out_confirmation_frames
        self.cooldown_frames = cooldown_frames

        # Internal state
        self._counters: Dict[EventType, int] = {e: 0 for e in EventType}
        self._last_decision_frame: int = -9999
        self._last_event: EventType = EventType.NONE
        self.decision_log: List[Decision] = []

    def process_frame(self,
                      frame_number: int,
                      ball_position: Optional[Tuple[int, int]],
                      ball_confidence: float = 1.0) -> Decision:
        """
        Process a single frame and return a Decision.

        Args:
            frame_number: Current frame index (0-based)
            ball_position: (x, y) center of the ball, or None if not detected
            ball_confidence: Detection confidence (0-1)

        Returns:
            Decision object. If no event occurred, event=EventType.NONE.
        """
        # No ball detected — reset all counters
        if ball_position is None:
            self._reset_counters()
            return Decision(EventType.NONE, frame_number, (0, 0), 0.0)

        # We're in cooldown — don't trigger new events
        frames_since_last = frame_number - self._last_decision_frame
        if frames_since_last < self.cooldown_frames:
            return Decision(EventType.NONE, frame_number, ball_position, ball_confidence)

        bx, by = ball_position
        f = self.field

        # Evaluate all conditions and increment/reset counters
        conditions = {
            EventType.GOAL_LEFT:   f.ball_in_left_goal(bx, by),
            EventType.GOAL_RIGHT:  f.ball_in_right_goal(bx, by),
            EventType.OUT_LEFT:    f.ball_out_left(bx, by),
            EventType.OUT_RIGHT:   f.ball_out_right(bx, by),
            EventType.OUT_TOP:     f.ball_out_top(bx, by),
            EventType.OUT_BOTTOM:  f.ball_out_bottom(bx, by),
        }

        for event, triggered in conditions.items():
            if triggered:
                self._counters[event] += 1
            else:
                self._counters[event] = 0

        # Check thresholds — goals need more confirmation than out
        required = {
            EventType.GOAL_LEFT: self.goal_conf_frames,
            EventType.GOAL_RIGHT: self.goal_conf_frames,
            EventType.OUT_LEFT: self.out_conf_frames,
            EventType.OUT_RIGHT: self.out_conf_frames,
            EventType.OUT_TOP: self.out_conf_frames,
            EventType.OUT_BOTTOM: self.out_conf_frames,
        }

        for event, threshold in required.items():
            if self._counters[event] >= threshold:
                decision = Decision(
                    event=event,
                    frame_number=frame_number,
                    ball_position=ball_position,
                    confidence=ball_confidence
                )
                self._last_decision_frame = frame_number
                self._last_event = event
                self._reset_counters()
                self.decision_log.append(decision)
                return decision

        return Decision(EventType.NONE, frame_number, ball_position, ball_confidence)

    def _reset_counters(self):
        """Reset all event counters to zero."""
        for k in self._counters:
            self._counters[k] = 0

    def get_summary(self) -> Dict:
        """Return a summary of all decisions made during processing."""
        goals = [d for d in self.decision_log
                 if d.event in (EventType.GOAL_LEFT, EventType.GOAL_RIGHT)]
        outs = [d for d in self.decision_log
                if d.event not in (EventType.GOAL_LEFT, EventType.GOAL_RIGHT,
                                   EventType.NONE)]
        return {
            "total_decisions": len(self.decision_log),
            "goals": len(goals),
            "out_events": len(outs),
            "decision_log": [
                {"frame": d.frame_number, "event": d.event.name,
                 "message": d.message, "confidence": round(d.confidence, 3)}
                for d in self.decision_log
            ]
        }
