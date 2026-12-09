"""Anomaly detection, a first draft for testing: high speed and rapid acceleration from Doppler alone.

Flags go only to the --anomalies log; nothing reaches the wire. See docs/anomaly-detection.md.
"""

from .config import WAVELENGTH_KM

HIGH_SPEED = "kinematic.high_speed"
RAPID_ACCELERATION = "kinematic.rapid_acceleration"

MACH1_M_S = 343.0
A_MAX_M_S2 = 10 * 9.80665
HIGH_SPEED_RUN = 3
JUNCTION_S = 1.0
JUNCTION_KM = 1.0
JUNCTION_DETECTIONS = 3


def high_speed_hz():
    """The Doppler of Mach 1 seen head-on, the most range rate it can give: speed is at least |range rate| / 2."""
    return 2 * MACH1_M_S / (WAVELENGTH_KM() * 1000)


def max_rate_hz_s():
    """The fastest Doppler change 10 g can give, bistatic range acceleration being at most twice the target's."""
    return 2 * A_MAX_M_S2 / (WAVELENGTH_KM() * 1000)


def _detections(track):
    return [(t, m) for t, m in zip(track.history["timestamps"], track.history["measurements"]) if m]


class AnomalyDetector:
    """Watches every frame's tracks and writes each flag once per track and type."""

    def __init__(self, writer=None):
        self.writer = writer
        self.flagged = set()

    def clear(self):
        self.flagged.clear()

    def observe(self, tracks, timestamp):
        confirmed = [t for t in tracks if t.id]
        for track in confirmed:
            if track.last_update_ms == timestamp:
                self._high_speed(track, timestamp)
                self._in_track(track, timestamp)
        for track in tracks:
            if track.last_update_ms == timestamp and len(_detections(track)) == JUNCTION_DETECTIONS:
                self._junction(track, confirmed, timestamp)

    def _high_speed(self, track, timestamp):
        last = _detections(track)[-HIGH_SPEED_RUN:]
        if len(last) == HIGH_SPEED_RUN and all(abs(m["doppler"]) >= high_speed_hz() for _, m in last):
            self._flag(HIGH_SPEED, track, timestamp, doppler_hz=last[-1][1]["doppler"], delay_km=last[-1][1]["delay"])

    def _in_track(self, track, timestamp):
        last = _detections(track)[-2:]
        if len(last) == 2:
            self._step(track, *last, timestamp, "in track")

    def _junction(self, new, confirmed, timestamp):
        start, first = _detections(new)[0]
        for track in confirmed:
            if track is new or not 0 < start - track.last_update_ms <= JUNCTION_S * 1000:
                continue
            before = _detections(track)[-1]
            if abs(first["delay"] - before[1]["delay"]) <= JUNCTION_KM:
                self._step(track, before, (start, first), timestamp, "new track")

    def _step(self, track, before, after, timestamp, where):
        gap_s = (after[0] - before[0]) / 1000.0
        change = after[1]["doppler"] - before[1]["doppler"]
        if gap_s > 0 and abs(change) / gap_s > max_rate_hz_s():
            self._flag(
                RAPID_ACCELERATION,
                track,
                timestamp,
                where=where,
                doppler_before_hz=before[1]["doppler"],
                doppler_after_hz=after[1]["doppler"],
                delay_km=after[1]["delay"],
                gap_s=gap_s,
                rate_hz_s=round(change / gap_s, 1),
            )

    def _flag(self, detector, track, timestamp, **fields):
        if (track.id, detector) in self.flagged:
            return
        self.flagged.add((track.id, detector))
        if self.writer:
            self.writer.write_flag(
                {
                    "timestamp": timestamp,
                    "detector": detector,
                    "track_id": track.id,
                    "stitch_id": track.stitch_id or track.id,
                    "adsb_hex": track.adsb_hex,
                    **fields,
                }
            )
