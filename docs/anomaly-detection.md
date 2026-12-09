# Anomaly detection

The tracker has a **first-draft detector for testing** ("The first draft",
below): two checks on Doppler, high speed and rapid acceleration, whose flags go
only to a log on the node. Nothing reaches the wire. It replaces a legacy
detector, removed on 2026-10-09 so that a new one could be built from scratch on
the improved tracker.

## Why the old detector went

- **It judged ADS-B, not the radar.** Nine of its ten checks read ADS-B fields
  (reported speed, heading, position, altitude, hex). Only the supersonic check
  used the radar, through a fixed Doppler threshold. A target without a
  transponder, which is what a passive radar is uniquely placed to see, got one
  test.
- **On live data it only caught the tracker's own mistakes.** Over 34.5 hours of
  v0.4.0 on jonathan-node-1, 4 of 1,315 tracks were flagged, all as identity
  swaps on ADS-B aircraft: tracks that had jumped onto a second aircraft. Once the
  gate was sized from the resolution cell (docs/measurement-noise.md), it flagged
  nothing in 8.8 hours.
- **It latched on fixed thresholds.** Three net observations raised a flag for
  the track's lifetime, so its false-alarm rate was whatever the thresholds
  happened to give at each site.

## What stays on the wire, and why

`events.jsonl`, `GET /frame` and the history record still carry the three
fields consumers expect, because retina-telemetry requires them on every track
and they are required in its `node-ingest-v1` schema:

| Field | Value now |
| --- | --- |
| `is_anomalous` | always `false` |
| `anomaly_types` | always `[]` |
| `max_velocity_ms` | the largest speed floor seen, `|range rate| / 2`, in m/s |

`max_velocity_ms` used to mix ADS-B ground speed with a Doppler-derived value.
It is now radar only. Bistatic range rate can never exceed twice the target's
speed, so `|range rate| / 2` is a floor on the target's speed in any geometry.

The writers (`TrackEventWriter.write_event`, `DetectionHistory`) still accept
real values for the flags, so the new detector can set them without a wire
change.

## What was removed

All of the per-track checks and their state in `Track` (supersonic from Doppler
and from ADS-B speed, instant acceleration, 10 g acceleration, instant turn,
sustained orbit, frozen position, altitude jump, identity swap, long hover),
their thresholds in `config.py`, the synthetic scorer's anomaly metrics, the
anomaly test suites (`test_anomaly_detection.py`, `test_anomaly_mofn.py`,
`test_integration_synthetic.py` and its `motion_patterns.py`), and
`docker-compose.integration-test.yml`, which existed to confirm anomaly flags
and no longer ran (it built directories this repo does not contain).

One behaviour change follows from removing the identity-swap check: a track's
`adsb_hex` is now the first valid hex it was labelled with, and no longer
switches when a second aircraft's hex appears on it.

## The first draft

Agreed with Josh on 2026-12-07: start simple, test it, and add a guard only
where a test shows a false flag. Code: `retina_tracker/anomaly.py`; tests:
`tests/test_anomaly.py`. The two classes that matter are **high speed** and
**rapid acceleration or deceleration**.

| Type | Flags when | Threshold |
| --- | --- | --- |
| `kinematic.high_speed` | A confirmed track's last 3 detections all have \|Doppler\| at or past Mach 1 seen head-on, `2 × 343 m/s / λ` | 487 Hz at 213 MHz; 1,247 Hz at 545 MHz, beyond the ±1000 Hz span, so it cannot fire at UHF |
| `kinematic.rapid_acceleration` | Doppler changes faster than 10 g can make it, `2 × 10 g / λ` per second: between a confirmed track's last two detections, or between a confirmed track's last detection and the first of a new track that starts within 1 s and 1 km of it, checked once the new track has 3 detections | 139 Hz/s at 213 MHz; 357 Hz/s at 545 MHz |

Speed is at least `|range rate| / 2` in any bistatic geometry, and bistatic
range acceleration is at most twice the target's, so both thresholds are the
most an aircraft within the limits could show.

**Why a new track counts.** The tracker's gate does not follow a step: a track
at +240 Hz whose target jumps to +560 Hz in one frame coasts and is deleted,
and a new track starts at +560 Hz where it stopped. So a step shows as one track
stopping and another starting. The check runs when the new track, tentative or
confirmed, takes its third detection: checked at its first, a single stray
detection near where a track stopped was enough, and that flagged 676 times in
12 hours of recorded frames against 13 with the wait (below).

**Output.** With `--anomalies <path>`, one JSON line per flag, at most once per
track and type: `timestamp`, `detector`, `track_id`, `stitch_id`, `adsb_hex`,
and the Doppler and delay that raised it (for a step: `where`, `in track` or
`new track`, `doppler_before_hz`, `doppler_after_hz`, `gap_s`, `rate_hz_s`).
The log appends across restarts, where the events file truncates, so a test
run's flags survive one. `is_anomalous` and `anomaly_types` stay as above.

### Known limits, for testing

- **Geometry is ignored.** Near the antennas an ordinary aircraft's bistatic
  acceleration can exceed `2 × 10 g`, and a new track 1 km from a stopped one
  need not be the same object. First replay, 2026-12-07, of one 4 h history
  snapshot per node (every detection the tracker was given), through the
  tracker: no high-speed flags; rapid acceleration 12 at fairforest B, 1 at
  jn1 and 0 at jn2, every one at a new track 0.9-5.7 km of delay from the
  antennas and only just past the threshold (140-230 Hz/s). That is the
  geometric term this draft leaves out; it is the next guard if testing
  confirms it.
- **What the radar can detect.** Measured on 2026-12-06 by simulation through
  each node's geometry, CPI and detection floor: a tracked airliner's median
  SNR (about 10.5 dB) is only 3-4 dB above the floor (about 7 dB). A target's
  energy smears across delay cells at high range rate (about 6 dB lost at
  700 m/s) and across Doppler bins under sustained acceleration (about 10 dB
  at 10 g bistatic at VHF), so supersonic or hard-manoeuvring targets with an
  airliner's echo are often not detected at all. A sudden step costs only the
  CPI it happens in.
- **One node gives outliers, not verified anomalies.** Corroboration between
  nodes is for retina-telemetry.

Background, git-ignored: two literature reviews in `data/literature/anomaly/`,
and the simulation and replay scripts in
`data/calibration/validate/scripts-jumps/` (`anomaly_envelope.py`,
`anomaly_draft_replay.py`).
