"""Stitching: linking a tracker's fragments of one aircraft into a chain by stitch_id. See docs/stitching.md."""

from collections import OrderedDict
from dataclasses import dataclass

from .history import WINDOW_S as STITCH_WINDOW_S

MIN_STITCH_LABELS = 2


@dataclass
class _Fragment:
    stitch_id: str
    last_ms: int
    track_id: str
    alive: bool = True


class Stitcher:
    """Owns the chain state the stitches share. Never mutates a Track: it returns the chain id to carry."""

    def __init__(self):
        self.latest_fragment = OrderedDict()

    def clear(self):
        self.latest_fragment.clear()

    def adsb(self, track):
        """The chain id a confirmed fragment carrying an ADS-B hex should carry; None while undecided.

        Decided once, when the track first has an id and its hex on MIN_STITCH_LABELS detections. The
        previous fragment must have ended before this one began; while it is only coasting the decision
        waits.
        """
        if not (track.id and track.adsb_hex) or track.n_labelled < MIN_STITCH_LABELS:
            return track.stitch_id
        stitch_id = track.stitch_id
        if stitch_id is None:
            previous = self.latest_fragment.get(track.adsb_hex)
            before = previous is not None and previous.last_ms < track.birth_timestamp
            if before and previous.alive:
                return None
            stitch_id = previous.stitch_id if before else track.id
        self.latest_fragment[track.adsb_hex] = _Fragment(stitch_id, track.last_update_ms, track.id)
        self.latest_fragment.move_to_end(track.adsb_hex)
        return stitch_id

    def ended(self, track_id, adsb_hex):
        fragment = self.latest_fragment.get(adsb_hex)
        if fragment is not None and fragment.track_id == track_id:
            fragment.alive = False

    def prune(self, now_ms):
        cutoff = now_ms - STITCH_WINDOW_S * 1000
        while self.latest_fragment and next(iter(self.latest_fragment.values())).last_ms < cutoff:
            self.latest_fragment.popitem(last=False)
