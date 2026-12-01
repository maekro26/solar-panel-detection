"""What a video showed, class by class: the totals of a processed video or of one played live."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from .detection import Detection
from .tracking import Tracker


class ClassSummary(BaseModel):
    cls: str
    frames: int  # processed frames that show it
    max_at_once: int
    unique: int  # tracks with at least min_hits sightings; approximate
    mean_conf: float


class TrackSummary(BaseModel):
    id: int
    cls: str
    first_s: float
    last_s: float
    hits: int
    max_conf: float


@dataclass
class _Tally:
    frames: int = 0
    max_at_once: int = 0
    count: int = 0
    conf: float = 0.0


@dataclass
class ClassCounter:
    """Fed frame by frame; keeps totals only, not the frames."""

    frames: int = 0
    _tallies: dict[str, _Tally] = field(default_factory=dict)

    def add(self, detections: Sequence[Detection]) -> None:
        self.frames += 1
        here: dict[str, int] = {}
        for d in detections:
            here[d.cls] = here.get(d.cls, 0) + 1
            tally = self._tallies.setdefault(d.cls, _Tally())
            tally.count += 1
            tally.conf += d.conf
        for cls, n in here.items():
            tally = self._tallies[cls]
            tally.frames += 1
            tally.max_at_once = max(tally.max_at_once, n)

    def classes(self, tracker: Tracker, min_hits: int) -> list[ClassSummary]:
        counted = [t for t in tracker.tracks if t.hits >= min_hits]
        return [
            ClassSummary(
                cls=cls,
                frames=tally.frames,
                max_at_once=tally.max_at_once,
                unique=sum(t.cls == cls for t in counted),
                mean_conf=round(tally.conf / tally.count, 3),
            )
            for cls, tally in sorted(self._tallies.items())
        ]


def track_summaries(tracker: Tracker, min_hits: int, fps: float) -> list[TrackSummary]:
    return [
        TrackSummary(
            id=t.id,
            cls=t.cls,
            first_s=round(t.first / fps, 2),
            last_s=round(t.last / fps, 2),
            hits=t.hits,
            max_conf=round(max(t.confs), 3),
        )
        for t in sorted(tracker.tracks, key=lambda t: t.first)
        if t.hits >= min_hits
    ]
