"""What a video showed, class by class: the totals of a processed video or of one played live."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from .detection import Detection
from .tracking import Track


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

    def classes(self, log: "TrackLog") -> list[ClassSummary]:
        return [
            ClassSummary(
                cls=cls,
                frames=tally.frames,
                max_at_once=tally.max_at_once,
                unique=log.unique[cls],
                mean_conf=round(tally.conf / tally.count, 3),
            )
            for cls, tally in sorted(self._tallies.items())
        ]


class TrackLog:
    """The finished tracks with enough sightings. All are counted; `limit` bounds how many are kept to be listed."""

    def __init__(self, min_hits: int, limit: int | None = None):
        self.min_hits, self.limit = min_hits, limit
        self.unique: Counter[str] = Counter()
        self._kept: list[Track] = []

    def add(self, track: Track) -> None:
        if track.hits < self.min_hits:
            return
        self.unique[track.cls] += 1
        if self.limit is None or len(self._kept) < self.limit:
            self._kept.append(track)

    def summaries(self, fps: float) -> list[TrackSummary]:
        return [
            TrackSummary(
                id=t.id,
                cls=t.cls,
                first_s=round(t.first / fps, 2),
                last_s=round(t.last / fps, 2),
                hits=t.hits,
                max_conf=round(t.max_conf, 3),
            )
            for t in sorted(self._kept, key=lambda t: t.first)
        ]
