"""Tests for the physics stitch: linking an ended fragment to the one that continues it from motion alone.

The rule, its measurements and its precedence beside the ADS-B stitch are in docs/stitching.md.
"""

from types import SimpleNamespace

import pytest

from retina_tracker import stitch
from retina_tracker.config import load_config, set_config
from retina_tracker.kalman import doppler_to_range_rate, range_rate_to_doppler
from retina_tracker.stitch import READY_MS, Snapshot, Stitcher, Window
from retina_tracker.tracker import Tracker

FRAME_S = 0.5
BAD_KM = 1.5


def configure(blank=15.0):
    cfg = load_config(None)
    cfg["radar"]["center_frequency"] = 213e6
    cfg["radar"]["doppler_blank_hz"] = blank
    set_config(cfg)


@pytest.fixture(autouse=True)
def node():
    configure()


def frames(start_s, end_s):
    n = int(round((end_s - start_s) / FRAME_S))
    return [start_s + i * FRAME_S for i in range(n + 1)]


def line(r0, rr, t0=0.0):
    """A path in bistatic range: delay r0 km at t0, constant range rate rr km/s."""
    return lambda t: (r0 + rr * (t - t0), rr)


def fragment(track_id, times, path, interference=0.0, bad=()):
    delays, dopplers = [], []
    for i, t in enumerate(times):
        delay, rr = path(t)
        delays.append(delay + (BAD_KM if i in bad else 0.0))
        dopplers.append(float(range_rate_to_doppler(rr)))
    t_ms = tuple(int(round(t * 1000)) for t in times)
    window = Window(t_ms, tuple(delays), tuple(dopplers), tuple(15.0 for _ in times))
    return Snapshot(track_id, t_ms[0], t_ms[-1], interference, window)


def follow(stitcher, a, b):
    """B started after A; both are known to the stitcher."""
    stitcher.started(b.track_id, b.first_ms)
    stitcher.head(b)
    stitcher.ended(a)


def labelled(track_id, adsb_hex, birth_ms, last_ms):
    return SimpleNamespace(
        id=track_id, adsb_hex=adsb_hex, n_labelled=5, stitch_id=None, birth_timestamp=birth_ms, last_update_ms=last_ms
    )


def decide(stitcher, a):
    return stitcher.decide(a.last_ms + READY_MS)


SMOOTH = line(20.0, 0.1)


def test_a_fragment_continuing_smoothly_across_a_gap_is_linked():
    s = Stitcher()
    a, b = fragment("A", frames(0, 10), SMOOTH), fragment("B", frames(18, 28), SMOOTH)
    follow(s, a, b)
    [link] = decide(s, a)
    assert (link.prev_id, link.track_id, link.stitch_id, link.rule) == ("A", "B", "A", "continuation")


def test_nothing_is_decided_before_every_possible_successor_has_been_seen():
    s = Stitcher()
    a, b = fragment("A", frames(0, 10), SMOOTH), fragment("B", frames(18, 28), SMOOTH)
    follow(s, a, b)
    assert s.decide(a.last_ms + READY_MS - 1) == []
    assert len(s.decide(a.last_ms + READY_MS)) == 1


def test_a_fragment_that_changes_speed_away_from_the_blank_is_not_linked():
    s = Stitcher()
    a = fragment("A", frames(0, 10), SMOOTH)
    b = fragment("B", frames(18, 28), line(SMOOTH(18)[0], 0.05, t0=18))
    follow(s, a, b)
    assert decide(s, a) == []


def test_two_aircraft_ending_and_starting_together_are_each_linked_to_their_own():
    s = Stitcher()
    other = line(23.0, 0.1)
    a1, a2 = fragment("A1", frames(0, 10), SMOOTH), fragment("A2", frames(0, 10), other)
    b1, b2 = fragment("B1", frames(16, 26), SMOOTH), fragment("B2", frames(16, 26), other)
    for b in (b1, b2):
        s.started(b.track_id, b.first_ms)
        s.head(b)
    s.ended(a1)
    s.ended(a2)
    links = decide(s, a1)
    assert {(x.prev_id, x.track_id) for x in links} == {("A1", "B1"), ("A2", "B2")}


def test_a_pair_spoiled_by_two_bad_detections_is_still_linked(monkeypatch):
    a = fragment("A", frames(0, 10), SMOOTH, bad=(19, 20))
    b = fragment("B", frames(18, 28), SMOOTH)
    monkeypatch.setattr(stitch, "DROP", 0)
    s = Stitcher()
    follow(s, a, b)
    assert decide(s, a) == []
    monkeypatch.setattr(stitch, "DROP", 2)
    s = Stitcher()
    follow(s, a, b)
    assert len(decide(s, a)) == 1


def test_two_different_hexes_are_never_linked():
    s = Stitcher()
    a, b = fragment("A", frames(0, 10), SMOOTH), fragment("B", frames(18, 28), SMOOTH)
    s.adsb(labelled("A", "abc123", a.first_ms, a.last_ms))
    s.adsb(labelled("B", "def456", b.first_ms, b.first_ms))
    follow(s, a, b)
    assert decide(s, a) == []


def test_two_fragments_of_one_hex_are_left_to_the_adsb_stitch():
    s = Stitcher()
    a, b = fragment("A", frames(0, 10), SMOOTH), fragment("B", frames(18, 28), SMOOTH)
    s.adsb(labelled("A", "abc123", a.first_ms, a.last_ms))
    follow(s, a, b)
    s.adsb(labelled("B", "abc123", b.first_ms, b.first_ms))
    assert decide(s, a) == []
    assert s.predecessor["B"] == "A"


def test_a_fragment_the_adsb_stitch_already_continued_is_not_linked_again():
    s = Stitcher()
    p = labelled("P", "abc123", 0, 1000)
    s.adsb(p)
    s.ended(fragment("P", frames(0, 1), SMOOTH))
    a, b = fragment("A", frames(2, 12), SMOOTH), fragment("B", frames(20, 30), SMOOTH)
    assert s.adsb(labelled("B", "abc123", b.first_ms, b.first_ms)) == "P"
    follow(s, a, b)
    assert decide(s, a) == []


def test_an_unlabelled_fragment_continuing_a_hex_chain_becomes_its_end():
    s = Stitcher()
    a, b = fragment("A", frames(0, 10), SMOOTH), fragment("B", frames(18, 28), SMOOTH)
    s.adsb(labelled("A", "abc123", a.first_ms, a.last_ms))
    follow(s, a, b)
    s.ended(b)
    assert len(decide(s, a)) == 1
    later = labelled("C", "abc123", b.last_ms + 60_000, b.last_ms + 60_000)
    assert s.adsb(later) == "A"
    assert s.predecessor["C"] == "B"


def test_an_interferer_built_fragment_is_never_linked():
    s = Stitcher()
    a = fragment("A", frames(0, 10), SMOOTH, interference=0.9)
    follow(s, a, fragment("B", frames(18, 28), SMOOTH))
    assert decide(s, a) == []


def crossing(edge_hz, gap_s=6.0):
    """A turn through zero Doppler: constant range rate either side, meeting in delay mid-gap."""
    rr_a = float(doppler_to_range_rate(edge_hz))
    rr_b = float(doppler_to_range_rate(-edge_hz))
    a = fragment("A", frames(0, 10), line(20.0, rr_a))
    meet_t = 10 + gap_s / 2
    meet_r = 20.0 + rr_a * meet_t
    b = fragment("B", frames(10 + gap_s, 20 + gap_s), line(meet_r, rr_b, t0=meet_t))
    return a, b


def test_a_manoeuvre_whose_gap_the_blank_explains_is_linked_by_the_notch_rule():
    s = Stitcher()
    a, b = crossing(16.0)
    follow(s, a, b)
    [link] = decide(s, a)
    assert link.rule == "notch"


def test_a_manoeuvre_too_fast_for_the_blank_to_explain_is_not_linked():
    s = Stitcher()
    a, b = crossing(32.0)
    follow(s, a, b)
    assert decide(s, a) == []


def test_a_gap_with_no_frame_in_it_is_never_explained_by_the_blank():
    s = Stitcher()
    rr_a, rr_b = float(doppler_to_range_rate(-40.0)), float(doppler_to_range_rate(-46.0))
    a = fragment("A", frames(0, 10), line(20.0, rr_a))
    b = fragment("B", frames(10.5, 20.5), line(20.0 + rr_a * 10.25, rr_b, t0=10.25))
    follow(s, a, b)
    assert decide(s, a) == []


def test_a_crossing_that_needs_more_than_the_acceleration_cap_is_not_linked():
    s = Stitcher()
    a, b = crossing(32.0, gap_s=1.5)
    follow(s, a, b)
    assert decide(s, a) == []


def test_the_notch_rule_is_off_while_the_blank_is_unknown():
    configure(blank=None)
    s = Stitcher()
    a, b = crossing(16.0)
    follow(s, a, b)
    assert decide(s, a) == []


def test_a_chain_of_three_names_its_first_fragment():
    s = Stitcher()
    a, b = fragment("A", frames(0, 10), SMOOTH), fragment("B", frames(18, 28), SMOOTH)
    c = fragment("C", frames(36, 46), SMOOTH)
    follow(s, a, b)
    assert [x.stitch_id for x in decide(s, a)] == ["A"]
    follow(s, fragment("B", frames(18, 28), SMOOTH), c)
    assert [(x.track_id, x.stitch_id) for x in decide(s, b)] == [("C", "A")]


class Recorder:
    def __init__(self):
        self.events = []

    def write_event(self, track_id, timestamp, length, detections, **fields):
        self.events.append({"track_id": track_id, "detections": list(detections), **fields})


def fly(tracker, start, end, adsb_hex=None):
    rr = doppler_to_range_rate(-80.0)
    for i in range(start, end):
        t = i * FRAME_S
        det = {"delay": 20.0 + rr * t, "doppler": -80.0, "snr": 15.0, "adsb": {"hex": adsb_hex} if adsb_hex else None}
        tracker.process_frame([det], int(t * 1000))


def quiet(tracker, start, end):
    for i in range(start, end):
        tracker.process_frame([], int(i * FRAME_S * 1000))


def test_an_aircraft_without_adsb_across_a_gap_is_one_chain_even_after_its_second_fragment_ends():
    recorder = Recorder()
    tracker = Tracker(event_writer=recorder)
    fly(tracker, 0, 40)
    first = tracker.tracks[0]
    quiet(tracker, 40, 56)
    fly(tracker, 56, 80)
    second = next(t for t in tracker.tracks if t is not first)
    quiet(tracker, 80, 160)
    assert second.retired and second.stitch_id == first.id and second.stitch_kind == "physics"
    last = [e for e in recorder.events if e["track_id"] == second.id][-1]
    assert last["detections"] == [] and last["stitch_id"] == first.id and last["stitch_kind"] == "physics"


@pytest.mark.parametrize("last_frame", [147, 149])
def test_a_link_decided_after_the_second_fragment_stopped_detecting_is_still_written(last_frame):
    recorder = Recorder()
    tracker = Tracker(event_writer=recorder)
    fly(tracker, 0, 40)
    first = tracker.tracks[0]
    quiet(tracker, 40, 56)
    fly(tracker, 56, last_frame + 1)
    second = next(t for t in tracker.tracks if t is not first)
    quiet(tracker, last_frame + 1, 220)
    assert second.stitch_id == first.id and second.stitch_kind == "physics"
    last = [e for e in recorder.events if e["track_id"] == second.id][-1]
    assert last["stitch_id"] == first.id and last["stitch_kind"] == "physics"


def test_an_adsb_link_is_marked_as_one():
    recorder = Recorder()
    tracker = Tracker(event_writer=recorder)
    fly(tracker, 0, 20, adsb_hex="abc123")
    quiet(tracker, 20, 40)
    fly(tracker, 40, 60, adsb_hex="abc123")
    second = tracker.tracks[-1]
    assert second.stitch_kind == "adsb"
    assert [e["stitch_kind"] for e in recorder.events if e["track_id"] == second.id][-1] == "adsb"
