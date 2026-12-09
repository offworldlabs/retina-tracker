"""Tests for the first-draft anomaly detector: high speed and rapid acceleration (docs/anomaly-detection.md)."""

import json
from types import SimpleNamespace

import pytest

from retina_tracker.anomaly import (
    HIGH_SPEED,
    RAPID_ACCELERATION,
    AnomalyDetector,
    high_speed_hz,
    max_rate_hz_s,
)
from retina_tracker.config import load_config, set_config
from retina_tracker.kalman import doppler_to_range_rate
from retina_tracker.output import AnomalyWriter
from retina_tracker.tracker import Tracker


class Sink:
    def __init__(self):
        self.flags = []

    def write_flag(self, record):
        self.flags.append(record)


def configure(fc):
    cfg = load_config(None)
    cfg["radar"].update(center_frequency=fc, doppler_min=-1000, doppler_max=1000, delay_max_bins=400)
    set_config(cfg)


@pytest.fixture(autouse=True)
def vhf():
    configure(213e6)


def fly(doppler, seconds=30.0, start_km=30.0):
    """Frames of one target whose Doppler at time t is doppler(t), through a Tracker; returns its flags."""
    sink = Sink()
    tracker = Tracker(anomaly_writer=sink)
    delay = start_km
    n = int(seconds / 0.5)
    for i in range(n + 20):
        t = i * 0.5
        frame = []
        if i < n:
            delay += float(doppler_to_range_rate(doppler(t))) * 0.5
            frame = [{"delay": delay, "doppler": doppler(t), "snr": 15.0}]
        tracker.process_frame(frame, i * 500)
    return sink.flags


def test_the_thresholds_follow_the_band():
    assert round(high_speed_hz()) == 487
    assert round(max_rate_hz_s()) == 139
    configure(545e6)
    assert round(high_speed_hz()) == 1247


def test_an_airliner_raises_nothing():
    assert fly(lambda t: 200.0) == []


def test_a_target_past_mach_1_is_flagged_once():
    [flag] = fly(lambda t: 600.0)
    assert flag["detector"] == HIGH_SPEED and flag["doppler_hz"] == 600.0


def test_the_same_doppler_at_uhf_is_not_past_mach_1():
    configure(545e6)
    assert fly(lambda t: 600.0) == []


@pytest.mark.parametrize("after", [560.0, 100.0, -150.0])
def test_a_step_the_tracker_cannot_follow_is_flagged_where_the_new_track_starts(after):
    flags = [f for f in fly(lambda t: 240.0 if t < 15.0 else after) if f["detector"] == RAPID_ACCELERATION]
    assert len(flags) == 1
    assert flags[0]["where"] == "new track"
    assert (flags[0]["doppler_before_hz"], flags[0]["doppler_after_hz"]) == (240.0, after)


def test_a_change_an_airframe_could_make_is_not_flagged():
    assert fly(lambda t: 240.0 if t < 15.0 else 280.0) == []


def test_a_step_inside_a_track_is_flagged():
    track = SimpleNamespace(
        id="a",
        stitch_id=None,
        adsb_hex=None,
        last_update_ms=1500,
        history={
            "timestamps": [0, 500, 1000, 1500],
            "measurements": [
                {"delay": 30.0, "doppler": 240.0},
                None,
                {"delay": 29.8, "doppler": 240.0},
                {"delay": 29.6, "doppler": 400.0},
            ],
        },
    )
    sink = Sink()
    AnomalyDetector(sink).observe([track], 1500)
    [flag] = sink.flags
    assert flag["where"] == "in track" and flag["rate_hz_s"] == 320.0


def test_the_anomaly_log_appends_across_a_restart(tmp_path):
    path = tmp_path / "anomalies.jsonl"
    for timestamp in (1000, 2000):
        writer = AnomalyWriter(str(path))
        writer.write_flag({"timestamp": timestamp})
        writer.close()
    assert [json.loads(line)["timestamp"] for line in path.read_text().splitlines()] == [1000, 2000]
    assert AnomalyWriter(str(path)).bytes_written == path.stat().st_size
