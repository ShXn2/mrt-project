"""Line-crossing logic, kept free of OpenCV and YOLO so it can be unit tested."""

from dataclasses import dataclass, field
from typing import Optional

IN = "IN"
OUT = "OUT"


@dataclass
class LineCounter:
    """Count tracked people crossing a horizontal line.

    Moving down the frame across ``line_y`` counts as IN, moving up as OUT.
    Each track is counted at most once per direction, so someone hovering
    around the line does not inflate the totals.
    """

    line_y: int
    count_in: int = 0
    count_out: int = 0
    _last_y: dict = field(default_factory=dict, repr=False)
    _counted: set = field(default_factory=set, repr=False)

    def update(self, track_id: int, y: int) -> Optional[str]:
        """Record a track's new position and return IN, OUT or None."""
        previous = self._last_y.get(track_id)
        self._last_y[track_id] = y
        if previous is None:
            return None

        if previous < self.line_y <= y:
            direction = IN
        elif y < self.line_y <= previous:
            direction = OUT
        else:
            return None

        if (track_id, direction) in self._counted:
            return None
        self._counted.add((track_id, direction))

        if direction == IN:
            self.count_in += 1
        else:
            self.count_out += 1
        return direction

    def total(self, direction: str) -> int:
        return self.count_in if direction == IN else self.count_out
