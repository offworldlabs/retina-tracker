# retina-tracker

Multi-target tracker for bistatic passive radar detection data from [blah2](https://github.com/30hours/blah2).

## Overview

This tracker processes delay-Doppler detections to create continuous tracks of targets (typically commercial aircraft) in high-clutter environments. It uses:

- **Kalman filtering** with a constant-acceleration model on bistatic range, measurement noise measured on three nodes (docs/measurement-noise.md)
- **Global Nearest Neighbor (GNN)** data association with Hungarian algorithm
- **M-of-N confirmation** logic for track promotion
- **Tracklet-based initiation** for robust track creation

## Installation

```bash
git clone https://github.com/yourusername/retina-tracker.git
cd retina-tracker
pip install -r requirements.txt
```

## Usage

### Tracker

Process detection data and output tracks:

```bash
# Basic usage
python -m tracker.track_detections data/input.detection -o output/tracks.json

# With streaming JSONL output
python -m tracker.track_detections data/input.detection -s output/events.jsonl

# With visualization
python -m tracker.track_detections data/input.detection -o output/tracks.json -v output/tracks.png

# With custom config
python -m tracker.track_detections data/input.detection -c custom_config.yaml -o output/tracks.json
```

### Plotter

Visualize raw detection data:

```bash
python -m plotter.plot_detections data/input.detection -o output/detections.png
```

## Configuration

Edit `config.yaml` to adjust tracker parameters:

```yaml
tracker:
  m_threshold: 4          # Associations needed to confirm track
  n_window: 6             # Window for M-of-N logic
  n_delete: 10            # Missed frames before deletion
  gate_threshold: 9.0     # Chi-squared gate (99% confidence)
  detection_window: 20    # Rolling detection window size

process_noise:
  range_jerk: 1.0e-6      # Bistatic range jerk PSD floor (km^2/s^5), widened per site on the filter's own residuals

output:
  max_bytes: 67108864     # Rotate the -s events file at this size (64 MiB, 0 disables)
  backup_count: 1         # Rotated segments kept alongside the live file

adsb:
  enabled: false          # Enable ADS-B-assisted track initialization
  priority: true          # Prefer ADS-B tracks in data association
  reference_location:     # Sensor location for ENU coordinate system
    latitude: 37.7644     # San Francisco (150 Mississippi)
    longitude: -122.3954
    altitude: 23          # meters above WGS84 ellipsoid
```

### ADS-B-Assisted Tracking

When enabled, ADS-B matches attached to detections by blah2-api are used to:

1. **Label tracks**: a track carries the ICAO hex of the first valid match it takes, in its own `adsb_hex` field. Track IDs are sequential counters, never derived from the hex.
2. **Priority association**: ADS-B tracks get a 20% cost reduction during data association.

A track's state always starts from the radar detection itself, whose measurement noise (about 37 m in delay at 10 dB, docs/measurement-noise.md) is tighter than an ADS-B position.

**Backward Compatibility:**
- ADS-B disabled by default (`enabled: false`)
- Old detection format (no `adsb` field) continues to work
- Radar-only tracks still created when no ADS-B match available

## Output Formats

### Streaming JSONL (`-s` flag)

Each line is a self-contained track update:

```json
{
  "track_id": "250618-00012C",
  "stitch_id": "250618-000107",
  "stitch_kind": "adsb",
  "adsb_hex": "a12345",
  "adsb_initialized": true,
  "timestamp": 1718747750000,
  "length": 15,
  "detections": [
    {"timestamp": 1718747745000, "delay": 16.10, "doppler": 134.50, "snr": 16.2},
    {"timestamp": 1718747746000, "delay": 15.95, "doppler": 134.55, "snr": 17.1}
  ]
}
```

- `track_id`: Unique ID in YYMMDD-XXXXXX format, a sequential counter, never derived from the hex
- `stitch_id`: The `track_id` of the first fragment of the chain this track continues, or its own id when it continues none (docs/stitching.md)
- `stitch_kind`: How this fragment was linked to its predecessor, `adsb` (same hex) or `physics` (motion alone); null when it was not
- `adsb_hex`: ICAO hex identifier (null for radar-only tracks)
- `adsb_initialized`: Whether track was initialized with ADS-B data
- `timestamp`: Event timestamp (ms)
- `length`: Total detections associated with this track
- `detections`: Detections not already written for this track. A track's first event carries every detection it took before it was confirmed, up to 20, the one that started it included

### Outside store (`--outside-store`)

In `--tcp` mode, every confirmed track that took a detection beyond ±300 Hz is kept with its
neighbouring detections in `outside_tracks.sqlite` beside the `-s` events file, capped at
`--outside-max-mb` (256) with the oldest dropped first. Read it from the control surface with
`GET /outside` and `GET /outside/<id>`. See [docs/outside-store.md](docs/outside-store.md).

### Anomaly flags (`--anomalies`)

A first-draft detector for testing flags high speed and rapid acceleration from Doppler. With
`--anomalies <path>`, each flag is one JSON line, appended across restarts; the events file still
carries `is_anomalous: false` and `anomaly_types: []`. See [docs/anomaly-detection.md](docs/anomaly-detection.md).

### Tracks JSON (`-o` flag)

Complete track history for offline analysis.

## Input Format

Detection files from blah2 (`.detection`):

**Basic format** (delay-Doppler only):
```json
{"timestamp": 1718747745000, "delay": [16.1, 22.3], "doppler": [134.5, -50.2], "snr": [16.2, 12.1]}
{"timestamp": 1718747745500, "delay": [16.0, 22.2], "doppler": [134.6, -50.1], "snr": [15.8, 11.9]}
```

**Extended format** (with ADS-B association from blah2-arm#14):
```json
{
  "timestamp": 1718747745000,
  "delay": [16.1, 22.3],
  "doppler": [134.5, -50.2],
  "snr": [16.2, 12.1],
  "adsb": [
    {
      "hex": "a12345",
      "lat": 37.7749,
      "lon": -122.4194,
      "alt_baro": 5000,
      "gs": 250,
      "track": 45
    },
    null
  ]
}
```

The `adsb` array is parallel to `delay`/`doppler`/`snr` arrays. Each detection may have an ADS-B match (`null` if no match).

## Data Directory

Place your `.detection` files in the `data/` directory. This directory is gitignored to avoid committing large data files.

## License

Copyright (C) 2026 Offworld Labs

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU Affero General Public License as published by
the Free Software Foundation, either version 3 of the License, or (at your
option) any later version.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero
General Public License for more details.

The full licence text is in [LICENSE](LICENSE).

### Third-party code

Parts of this repository are derived from software released under the MIT
License. Those parts remain available under the MIT License, and their
copyright and permission notices are reproduced in [LICENSE-MIT](LICENSE-MIT),
as that licence requires. The combined work is distributed under the
GNU Affero General Public License, version 3 or later.
