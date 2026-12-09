"""Core Tracker class and GNN data association logic."""

import math
import numbers
import secrets
from collections import OrderedDict, deque
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import (
    DELAY_CELL_KM,
    DELAY_MAX_KM,
    DELAY_MIN_KM,
    DOPPLER_BIN_HZ,
    DOPPLER_MAX_HZ,
    DOPPLER_MIN_HZ,
    GATE_THRESHOLD,
    INTERFERENCE_ENABLED,
    INTERFERENCE_SUPPRESS,
    M_THRESHOLD,
    SHADOW_DELAY_KM,
    SHADOW_ENABLED,
    SHADOW_SNR_MARGIN_DB,
    TRACKLET_MAX_DELAY_RESIDUAL,
    TRACKLET_MAX_DOPPLER_RESIDUAL,
    TRACKLET_MAX_TIME_SPAN,
    get_config,
    ordered_bounds,
)
from .anomaly import AnomalyDetector
from .interference import DopplerOccupancy
from .kalman import KalmanFilter, delay_noise_scale, doppler_to_range_rate
from .stitch import FIT_WINDOW_S, Stitcher, snapshot
from .track import Track, TrackState

MERGE_WINDOW_MS = 5000
MAX_COMPLETED_TRACKS = 50
UNBOUNDED_ARCHIVE = None
MAX_FRAME_DT_S = 60.0
BACKWARDS_RUN_BEFORE_RESYNC = 3


# How long a frame's detections may wait for their tracks to resolve before
# the answer is forced. Nearly every detection resolves far sooner: one joining
# an already-confirmed track is settled on arrival, and a new track either
# promotes within N_WINDOW frames or is deleted. This exists for the case that
# does neither, a tentative track that keeps associating but never clears
# promotion, which would otherwise hold up the whole queue behind it.
MAX_PENDING_CLASSIFICATION_FRAMES = 60

# How many frames' results are held for GET /frame. A consumer asks about the
# frame it has just read from blah2-api, which is at most a few frames behind
# the one being processed, so this is slack for a slow poll rather than a
# history: 32 frames is tens of seconds at any node's frame rate.
MAX_FRAME_RECORDS = 32


def _new_run_id():
    """Names this process's track-id namespace.

    Track ids come from a daily counter that lives in the process, so a
    same-day restart hands out the ids it handed out before. Anything that
    keys on a track id across a restart needs to be told the namespace
    changed, and this is how. A start time alone would collide for two
    starts in one second, which a crash loop makes plausible.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


class Tracker:
    """Multi-target tracker using Kalman filtering and GNN data association."""

    def __init__(
        self,
        event_writer=None,
        detection_window=20,
        config=None,
        max_completed_tracks=MAX_COMPLETED_TRACKS,
        detection_sink=None,
        max_pending_classification_frames=MAX_PENDING_CLASSIFICATION_FRAMES,
        innovation_writer=None,
        retire_sink=None,
        anomaly_writer=None,
    ):
        self.kf = KalmanFilter()
        self.tracks = []
        self.all_tracks = []
        self.stitcher = Stitcher()
        self.completed_tracks = deque(maxlen=max_completed_tracks)
        self.last_timestamp = None
        self.detection_window = detection_window
        self._reset_counters()
        self.event_writer = event_writer
        self.config = config if config else get_config()
        # Optional. Receives every detection this tracker was given, classified
        # (see _drain_classifications). None costs nothing: the bookkeeping is
        # skipped entirely rather than computed and dropped.
        self.detection_sink = detection_sink
        # Optional. Receives one record per Kalman update so R and Q can be
        # calibrated from what the filter actually predicted. None costs
        # nothing: no record is built rather than built and dropped.
        self.innovation_writer = innovation_writer
        # Optional. Told about every confirmed track as it is deleted; must not block or raise. docs/outside-store.md.
        self.retire_sink = retire_sink
        self.anomalies = AnomalyDetector(anomaly_writer)
        self._max_pending_frames = max_pending_classification_frames
        self._pending_classification = deque()
        # Sized from the capture config at construction, because that is when
        # --blah2-config has been read. Whether it is consulted at all is read
        # per frame, as the shadow thresholds are.
        self.occupancy = DopplerOccupancy.from_config()
        self.run_id = _new_run_id()
        self.frame_records = OrderedDict()

    def reset(self):
        """Clear in-progress and completed-track state in place, as if
        freshly constructed.

        For a client (e.g. a passive-radar auto-calibration search) that
        reuses this same long-running instance across a search geometry
        change (a new tower means a new fc/tx position, so old delay/Doppler
        tracks are no longer meaningful) — mirrors blah2's own
        Tracker::reset() on an fc change. KalmanFilter holds no per-geometry
        state, so it doesn't need recreating.

        The run id survives, because the track-id counter does: ids do not
        repeat across a reset, so the namespace has not changed.
        """
        self.tracks = []
        self.all_tracks = []
        self.stitcher.clear()
        self.anomalies.clear()
        self.completed_tracks.clear()
        self.last_timestamp = None
        self._pending_classification.clear()
        self.occupancy.clear()
        self.frame_records.clear()
        self._reset_counters()

    def _reset_counters(self):
        self.frame_count = 0
        self.n_dt_clamped = 0
        self.n_frames_rejected = 0
        self.n_clock_resyncs = 0
        self.n_backwards = 0
        self.n_initiations_suppressed = 0
        self.n_detections_rejected = 0

    @staticmethod
    def _mark_shadows(detections):
        """Flag detections sitting behind a brighter return in delay.

        Multipath and range sidelobes put a weaker copy of a strong target at
        longer bistatic range. The copy obeys the same kinematics as the
        target it came from, so nothing downstream of the filter can tell it
        apart; the giveaway is a brighter detection sitting a short way in
        front of it in the same frame. Doppler is deliberately not compared:
        measured offsets ran to a median 35 Hz even for replicas within
        1.5 km, because the replica travels a different path.
        """
        if not SHADOW_ENABLED():
            for det in detections:
                det["shadowed"] = False
            return
        window = SHADOW_DELAY_KM()
        margin = SHADOW_SNR_MARGIN_DB()
        for det in detections:
            det["shadowed"] = any(
                0 < det["delay"] - other["delay"] <= window and other["snr"] - det["snr"] >= margin
                for other in detections
                if other is not det
            )

    def _reject_impossible(self, detections):
        """Drop what the node cannot have measured.

        blah2 computes its ambiguity map over a delay and Doppler span it is
        told, so a detection outside that span did not come from the map. It
        is a malformed frame, and the tracker is the trust boundary: nothing
        upstream of here has checked. A non-finite delay or Doppler is the
        same case, and would otherwise reach the filter and put a NaN through
        a covariance rather than being rejected.

        A non-finite SNR is rejected too. There is no SNR threshold any more,
        so such a detection would otherwise reach the filter, where SNR scales
        the measurement noise.

        Each bound is widened by one resolution cell, because the centroider
        interpolates between bin centres and a real peak in the outermost bin
        can land just outside it.

        Bounds are only applied when the node has said what they are. An
        invented bound is worse than none: it discards real detections and
        looks like a quiet sky. This is why every one of them defaults to
        None rather than to a plausible number.

        Counted rather than logged per detection. A node whose span is
        misconfigured would otherwise write a line per detection per frame,
        and the count is what makes the problem visible either way.
        """
        doppler_min, doppler_max = ordered_bounds(DOPPLER_MIN_HZ(), DOPPLER_MAX_HZ())
        delay_min, delay_max = ordered_bounds(DELAY_MIN_KM(), DELAY_MAX_KM())
        doppler_slack = DOPPLER_BIN_HZ()
        delay_slack = DELAY_CELL_KM()

        kept = []
        for det in detections:
            delay, doppler, snr = det.get("delay"), det.get("doppler"), det.get("snr")
            if not all(isinstance(v, numbers.Real) and math.isfinite(v) for v in (delay, doppler)):
                self.n_detections_rejected += 1
                continue
            if not isinstance(snr, numbers.Real) or not math.isfinite(snr):
                self.n_detections_rejected += 1
                continue
            if doppler_min is not None and doppler < doppler_min - doppler_slack:
                self.n_detections_rejected += 1
                continue
            if doppler_max is not None and doppler > doppler_max + doppler_slack:
                self.n_detections_rejected += 1
                continue
            if delay_min is not None and delay < delay_min - delay_slack:
                self.n_detections_rejected += 1
                continue
            if delay_max is not None and delay > delay_max + delay_slack:
                self.n_detections_rejected += 1
                continue
            kept.append(det)
        return kept

    def _mark_interference(self, detections, timestamp):
        """Flag detections sitting in a Doppler bin that behaves like a tone.

        Marked whether or not the mark is acted on, so that a node records
        what a suppressing tracker would have refused alongside the ADS-B
        labels that say whether refusing it would have cost an aircraft. The
        map is fed every detection above the SNR floor, including those that
        associate: once a tone has tracks of its own its detections stop being
        new, and a map built only from new ones would forget the tone exists.
        """
        if not INTERFERENCE_ENABLED():
            for det in detections:
                det["interfering"] = False
            return
        self.occupancy.observe(detections, timestamp)
        for det in detections:
            det["interfering"] = self.occupancy.is_interfering(det.get("doppler"))

    def process_frame(self, detections, timestamp):
        """Advance every track by one frame, `timestamp` in milliseconds.

        A timestamp that is not a finite number drops the frame.
        """
        self.frame_count += 1

        if not isinstance(timestamp, numbers.Real) or not math.isfinite(timestamp):
            self.n_frames_rejected += 1
            return

        if self.last_timestamp is not None:
            raw_dt = (timestamp - self.last_timestamp) / 1000.0
            dt = min(max(raw_dt, 0.0), MAX_FRAME_DT_S)
            if dt != raw_dt:
                self.n_dt_clamped += 1
            self.n_backwards = self.n_backwards + 1 if raw_dt <= 0 else 0
        else:
            dt = 0.5

        # No SNR threshold: noise is rejected by the gate and the physics, not
        # by a per-site setting. docs/measurement-noise.md.
        detections = self._reject_impossible(detections)

        self._mark_shadows(detections)
        self._mark_interference(detections, timestamp)

        for track in self.tracks:
            track.predict(dt)

        associations = self._associate(detections)

        associated_tracks = set()
        associated_detections = set()
        # detection index -> the Track it went into, for classification.
        # Every surviving detection ends up in some track: either an existing
        # one associates it, or it starts a tentative one below. The question
        # a consumer actually has is whether that track was ever confirmed.
        landed_in = {} if self.detection_sink is not None else None
        # Track -> the detection it took this frame, for the frame record.
        # Whether a track associated is decided here rather than read off its
        # state afterwards: a track promoted this frame reads ACTIVE whether
        # or not it associated, and the record must never call a track active
        # without the detection that made it so.
        took = {}

        _lazy_write = hasattr(self.event_writer, "write_event_lazy") if self.event_writer else False

        for track_idx, det_idx in associations:
            track = self.tracks[track_idx]
            det = detections[det_idx]
            track.update(det, timestamp, frame=self.frame_count)
            self._stitch(track)
            if self.innovation_writer:
                self.innovation_writer.write_residual(track.id, timestamp, track, det)
            if track.state_status == TrackState.COASTING:
                track.state_status = TrackState.ACTIVE
            associated_tracks.add(track_idx)
            associated_detections.add(det_idx)
            took[track] = det
            if landed_in is not None:
                landed_in[det_idx] = track

            if track.id and self.event_writer:
                _det_n = min(track.n_associated, self.detection_window)
                if _lazy_write:
                    self.event_writer.write_event_lazy(
                        track.id,
                        timestamp,
                        _det_n,
                        track,
                        adsb_hex=track.adsb_hex,
                        stitch_id=track.stitch_id or track.id,
                        stitch_kind=track.stitch_kind,
                        adsb_initialized=track.adsb_initialized,
                        max_velocity_ms=track.max_velocity_ms,
                        shadow_fraction=track.shadow_fraction(),
                        interference_fraction=track.interference_fraction(),
                    )
                else:
                    detections_window = track.get_recent_detections(n=self.detection_window)
                    self.event_writer.write_event(
                        track.id,
                        timestamp,
                        track.n_associated,
                        detections_window,
                        adsb_hex=track.adsb_hex,
                        stitch_id=track.stitch_id or track.id,
                        stitch_kind=track.stitch_kind,
                        adsb_initialized=track.adsb_initialized,
                        max_velocity_ms=track.max_velocity_ms,
                        shadow_fraction=track.shadow_fraction(),
                        interference_fraction=track.interference_fraction(),
                    )

        for i, track in enumerate(self.tracks):
            if i not in associated_tracks:
                track.mark_missed(timestamp, frame=self.frame_count)
                if track.state_status == TrackState.ACTIVE:
                    track.state_status = TrackState.COASTING

        for track in self.tracks:
            promoted = track.promote_if_ready()
            if promoted:
                track.id = Track._generate_id(timestamp)
                self._stitch(track)
                self.stitcher.started(track.id, track.birth_timestamp, track)
                if self.event_writer:
                    _det_n = min(track.n_associated, self.detection_window)
                    if _lazy_write:
                        self.event_writer.write_event_lazy(
                            track.id,
                            timestamp,
                            _det_n,
                            track,
                            adsb_hex=track.adsb_hex,
                            stitch_id=track.stitch_id or track.id,
                            stitch_kind=track.stitch_kind,
                            adsb_initialized=track.adsb_initialized,
                            max_velocity_ms=track.max_velocity_ms,
                        )
                    else:
                        detections_list = track.get_recent_detections(
                            n=min(track.n_observations, self.detection_window)
                        )
                        self.event_writer.write_event(
                            track.id,
                            timestamp,
                            _det_n,
                            detections_list,
                            adsb_hex=track.adsb_hex,
                            stitch_id=track.stitch_id or track.id,
                            stitch_kind=track.stitch_kind,
                            adsb_initialized=track.adsb_initialized,
                            max_velocity_ms=track.max_velocity_ms,
                        )

        # Initiation only. A detection in an interfering bin that an
        # established track claimed was associated above and is already in,
        # exactly as it would be crossing blah2's own notch, so an aircraft
        # flying through the interferer keeps the track it arrived with. What
        # is refused is letting the interferer start tracks of its own, which
        # is the only stage that can refuse them: an artefact track's
        # kinematics are flawless, because a tone puts a detection at every
        # delay in every frame and the track finds one exactly where it
        # predicted, so nothing downstream has grounds to reject it.
        suppress = INTERFERENCE_SUPPRESS()
        suppressed = []
        for i, det in enumerate(detections):
            if i not in associated_detections:
                if suppress and det.get("interfering"):
                    self.n_initiations_suppressed += 1
                    suppressed.append(det)
                    continue
                new_track = Track(det, timestamp, self.kf, frame=self.frame_count, config=self.config)
                self.tracks.append(new_track)
                took[new_track] = det
                if landed_in is not None:
                    landed_in[i] = new_track

        self._initiate_tracklets(timestamp)
        self.anomalies.observe(self.tracks, timestamp)

        for track in self.tracks:
            if track.id and self.stitcher.wants_head(track.id):
                if timestamp - track.birth_timestamp >= FIT_WINDOW_S * 1000:
                    self.stitcher.head(snapshot(track, head=True))

        deleted_tracks = [t for t in self.tracks if t.should_delete()]
        # Before the merge below, which can fold a later track into one that
        # died this frame and would report the sum as the track that died.
        deleted = [_frame_track(t, "deleted", None) for t in deleted_tracks if t.id]
        for track in deleted_tracks:
            # Latched here rather than inferred from absence later: this is
            # what makes "never confirmed" a settled answer instead of a
            # not-yet.
            track.retired = True
            if track.id:
                if self.stitcher.wants_head(track.id):
                    self.stitcher.head(snapshot(track, head=True))
                self.stitcher.ended(snapshot(track, head=False))
            if track.state_status == TrackState.ACTIVE or track.n_associated >= M_THRESHOLD():
                self.all_tracks.append(track)
            if track.id and self.retire_sink is not None:
                self.retire_sink.retire(track, self.run_id)
        self.tracks = [t for t in self.tracks if not t.should_delete()]

        self.stitcher.prune(timestamp)
        for link in self.stitcher.decide(timestamp):
            self._apply_physics_link(link, timestamp)

        # Entries older than the merge window can no longer be paired, so they
        # leave the O(window²) merge working set — but they stay reportable via
        # completed_tracks (bounded), which get_confirmed_tracks() also reads.
        if self.all_tracks:
            cutoff = timestamp - MERGE_WINDOW_MS
            retained = []
            for track in self.all_tracks:
                if track.death_timestamp >= cutoff:
                    retained.append(track)
                else:
                    self.completed_tracks.append(track)
            self.all_tracks = retained

        if len(self.all_tracks) > 1:
            self._merge_tracks()

        # After deletions and promotions, so this frame's own tracks may
        # already have settled.
        if self.detection_sink is not None:
            self._classify_frame(timestamp, landed_in, detections, suppressed)

        resync = self.n_backwards >= BACKWARDS_RUN_BEFORE_RESYNC
        if self.last_timestamp is None or timestamp > self.last_timestamp or resync:
            if resync:
                self.n_clock_resyncs += 1
                self.n_backwards = 0
                # The window now straddles two time bases, and the drift the
                # occupancy map takes out of each bin is a rate times an
                # elapsed time. Across a clock jump that elapsed time is
                # fiction, so every bin's scatter reads inflated and a clean
                # one could be convicted. Start the window again.
                self.occupancy.clear()
            self.last_timestamp = timestamp

        self._record_frame(timestamp, took, deleted)

    def _record_frame(self, timestamp, took, deleted):
        """Hold what this frame did to every confirmed track, for GET /frame.

        events.jsonl cannot answer that: a coasting track writes nothing and a
        deletion is silent there. A consumer that has to say which confirmed
        tracks are alive after a given frame, and which detection each took,
        reads it from here.
        """
        tracks = []
        for track in self.tracks:
            if not track.id:
                continue
            det = took.get(track)
            if det is None:
                tracks.append(_frame_track(track, "coasting", None))
            else:
                tracks.append(_frame_track(track, "active", det.get("frame_index")))
        tracks.extend(deleted)

        self.frame_records.pop(timestamp, None)
        self.frame_records[timestamp] = {"run": self.run_id, "timestamp": timestamp, "tracks": tracks}
        while len(self.frame_records) > MAX_FRAME_RECORDS:
            self.frame_records.popitem(last=False)

    def frame_record(self, timestamp=None):
        """The record for the frame at `timestamp`, the latest if None, or
        None if it is not held."""
        if timestamp is None:
            return next(reversed(self.frame_records.values()), None)
        return self.frame_records.get(timestamp)

    def _classify_frame(self, timestamp, landed_in, detections, suppressed):
        """Queue one frame's detections for classification, then drain.

        Splitting queue from drain is what keeps the stream in frame order:
        entries are only ever released from the front, so a consumer can
        append what it receives and rely on it being ordered by timestamp.

        A suppressed detection is carried separately because it is the one
        kind with no track to wait on. Its verdict is already final, and it is
        unassociated, which is what it is: it was refused a track of its own
        and no existing track claimed it.
        """
        self._pending_classification.append(
            {
                "timestamp": timestamp,
                "frame": self.frame_count,
                "pairs": [(det, landed_in[i]) for i, det in enumerate(detections) if i in landed_in],
                "suppressed": suppressed,
            }
        )
        self._drain_classifications()

    def _drain_classifications(self):
        """Release every frame at the front whose verdict is settled.

        "Associated" means the detection ended up in a track that was
        confirmed, which is not knowable when the detection arrives: a
        detection that starts a tentative track is unassociated at that
        moment and becomes associated a few frames later if the track
        promotes. Classifying on arrival would therefore be wrong for
        exactly the detections that matter most.

        So a frame waits until each of its tracks has settled — promoted
        (ever_confirmed) or deleted without promoting (retired) — and is then
        released with a final answer. A detection joining an already-confirmed
        track settles immediately, so a steady-state feed is not delayed at
        all; it is only the opening frames of a new track that wait.

        Stopping at the first unsettled frame rather than skipping past it is
        deliberate. Out-of-order release would break the one assumption a
        consumer buffering these wants to make.
        """
        if self.detection_sink is None:
            return
        while self._pending_classification:
            entry = self._pending_classification[0]
            aged_out = (self.frame_count - entry["frame"]) >= self._max_pending_frames
            if not aged_out and any(not (track.ever_confirmed or track.retired) for _det, track in entry["pairs"]):
                break

            associated = []
            unassociated = list(entry["suppressed"])
            for det, track in entry["pairs"]:
                # On an aged-out frame a still-tentative track reads as
                # unassociated, which is the true answer so far.
                (associated if track.ever_confirmed else unassociated).append(det)

            self._pending_classification.popleft()
            # below_snr is always empty now there is no threshold; it stays on
            # the wire because retina-gui draws it as a layer.
            self.detection_sink.write_detections(entry["timestamp"], associated, unassociated, [])

    def _associate(self, detections):
        if not self.tracks or not detections:
            return []

        n_tracks = len(self.tracks)
        n_dets = len(detections)
        cost_matrix = np.full((n_tracks, n_dets), 1e6)

        # Pre-compute detection measurements as a single (n_dets, 2) array
        # to avoid creating n_tracks × n_dets individual numpy arrays.
        det_z = np.array([[d["delay"], doppler_to_range_rate(d["doppler"])] for d in detections])
        det_snr = np.array([d.get("snr", 10.0) for d in detections])
        snr_weights = 20.0 / np.maximum(det_snr, 5.0)
        # Per-detection delay-noise scale, the same function update() applies.
        noise_scale = delay_noise_scale(det_snr)

        base_gate = GATE_THRESHOLD()
        adsb_priority = self.config.get("adsb", {}).get("priority")

        for i, track in enumerate(self.tracks):
            z_pred = track.get_predicted_measurement()
            # S_j = H P Hᵀ + R·s_j, R diagonal — vectorised analytic 2×2
            # inverse per detection (same trick as the old per-track inverse).
            B = track.get_innovation_base()
            r_delay = track.kf.R[0, 0]
            r_doppler = track.kf.R[1, 1]
            a = B[0, 0] + r_delay * noise_scale  # (n_dets,)
            d = np.full_like(a, B[1, 1] + r_doppler)  # (n_dets,)
            b = B[0, 1]
            c = B[1, 0]
            det_S = a * d - b * c
            pos_def = (a > 0) & (det_S > 1e-15)
            if not np.any(pos_def):
                continue

            gate = base_gate
            if track.state_status == TrackState.COASTING and track.n_missed > 0:
                gate = base_gate * min(1.0 + 0.1 * track.n_missed, 1.2)

            # Vectorized Mahalanobis distance for all detections at once:
            # nuᵀ S⁻¹ nu = (d·nu0² − (b+c)·nu0·nu1 + a·nu1²) / det(S)
            innovations = det_z - z_pred  # (n_dets, 2)
            nu0 = innovations[:, 0]
            nu1 = innovations[:, 1]
            mahal = np.full(len(detections), np.inf)
            mahal[pos_def] = (
                d[pos_def] * nu0[pos_def] ** 2 - (b + c) * nu0[pos_def] * nu1[pos_def] + a[pos_def] * nu1[pos_def] ** 2
            ) / det_S[pos_def]

            within_gate = mahal < gate
            if not np.any(within_gate):
                continue

            costs = mahal * snr_weights
            if adsb_priority and track.adsb_initialized:
                costs *= 0.8
            # Write only gated entries into cost matrix
            mask_indices = np.where(within_gate)[0]
            cost_matrix[i, mask_indices] = costs[mask_indices]

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        associations = [(r, c) for r, c in zip(row_ind, col_ind) if 0 <= cost_matrix[r, c] < 1e6]

        return associations

    def _initiate_tracklets(self, timestamp):
        for track in self.tracks:
            if track.state_status != TrackState.TENTATIVE:
                continue
            if track.n_associated < 3:
                continue

            measurements = track.history["measurements"]
            timestamps = track.history["timestamps"]

            assoc_indices = [i for i, m in enumerate(measurements) if m is not None]
            if len(assoc_indices) < 3:
                continue

            last_3_indices = assoc_indices[-3:]

            delays = []
            dopplers = []
            times = []

            for idx in last_3_indices:
                m = measurements[idx]
                t = timestamps[idx]
                delays.append(m["delay"])
                dopplers.append(m["doppler"])
                times.append(t / 1000.0)

            dt_total = times[-1] - times[0]
            if dt_total > TRACKLET_MAX_TIME_SPAN():
                continue
            if dt_total < 0.1:
                continue

            delay_velocity = (delays[-1] - delays[0]) / dt_total
            doppler_velocity = (dopplers[-1] - dopplers[0]) / dt_total

            delay_residuals = []
            doppler_residuals = []

            for i in range(len(times)):
                dt = times[i] - times[0]
                pred_delay = delays[0] + delay_velocity * dt
                pred_doppler = dopplers[0] + doppler_velocity * dt

                delay_residuals.append(abs(delays[i] - pred_delay))
                doppler_residuals.append(abs(dopplers[i] - pred_doppler))

            max_delay_residual = max(delay_residuals)
            max_doppler_residual = max(doppler_residuals)

            if (
                max_delay_residual < TRACKLET_MAX_DELAY_RESIDUAL()
                and max_doppler_residual < TRACKLET_MAX_DOPPLER_RESIDUAL()
                and not track.is_shadowed()
            ):
                track.state_status = TrackState.ACTIVE

                track.state[2] = doppler_to_range_rate(doppler_velocity)

                track.id = Track._generate_id(timestamp)
                self._stitch(track)
                self.stitcher.started(track.id, track.birth_timestamp, track)

                if self.event_writer:
                    detections_list = track.get_recent_detections(n=track.n_observations)
                    self.event_writer.write_event(
                        track.id,
                        timestamp,
                        track.n_associated,
                        detections_list,
                        adsb_hex=track.adsb_hex,
                        stitch_id=track.stitch_id or track.id,
                        stitch_kind=track.stitch_kind,
                        adsb_initialized=track.adsb_initialized,
                        max_velocity_ms=track.max_velocity_ms,
                        shadow_fraction=track.shadow_fraction(),
                        interference_fraction=track.interference_fraction(),
                    )

    def _stitch(self, track):
        track.stitch_id = self.stitcher.adsb(track)
        if track.stitch_kind is None and track.stitch_id not in (None, track.id):
            track.stitch_kind = "adsb"

    def _apply_physics_link(self, link, timestamp):
        """Carry a physics link onto its later fragment.

        It writes an event with no new detections at once, because the fragment may never detect again, and one that has
        ended tells the outside store, so the change still reaches every record of it. See docs/stitching.md.
        """
        track = link.ref
        if track is None:
            return
        track.stitch_id = link.stitch_id
        track.stitch_kind = "physics"
        if track.retired and track.n_outside and self.retire_sink is not None:
            self.retire_sink.restitch(self.run_id, track.id, track.stitch_id)
        if self.event_writer:
            self.event_writer.write_event(
                track.id,
                timestamp,
                track.n_associated,
                [],
                adsb_hex=track.adsb_hex,
                stitch_id=track.stitch_id,
                stitch_kind=track.stitch_kind,
                adsb_initialized=track.adsb_initialized,
                max_velocity_ms=track.max_velocity_ms,
                shadow_fraction=track.shadow_fraction(),
                interference_fraction=track.interference_fraction(),
            )

    def _merge_tracks(self):
        if len(self.all_tracks) < 2:
            return

        merged_indices = set()

        for i in range(len(self.all_tracks)):
            if i in merged_indices:
                continue

            track_a = self.all_tracks[i]

            for j in range(i + 1, len(self.all_tracks)):
                if j in merged_indices:
                    continue

                track_b = self.all_tracks[j]

                time_gap = abs(track_a.death_timestamp - track_b.birth_timestamp)
                if time_gap > MERGE_WINDOW_MS:
                    continue

                end_state_a = track_a.history["states"][-1]
                start_state_b = track_b.history["states"][0]

                delay_diff = abs(end_state_a[0] - start_state_b[0])
                rate_diff = abs(end_state_a[1] - start_state_b[1])

                if delay_diff < 5.0 and rate_diff < abs(doppler_to_range_rate(50.0)):
                    self._merge_track_pair(track_a, track_b)
                    merged_indices.add(j)
                    break

        self.all_tracks = [t for i, t in enumerate(self.all_tracks) if i not in merged_indices]

    def _merge_track_pair(self, track_a, track_b):
        track_a.history["timestamps"].extend(track_b.history["timestamps"])
        track_a.history["frames"].extend(track_b.history["frames"])
        track_a.history["states"].extend(track_b.history["states"])
        track_a.history["measurements"].extend(track_b.history["measurements"])
        track_a.history["state_status"].extend(track_b.history["state_status"])

        track_a.n_frames += track_b.n_frames
        track_a.n_associated += track_b.n_associated
        track_a.total_snr += track_b.total_snr
        track_a.death_timestamp = track_b.death_timestamp

        track_a.state = track_b.state
        track_a.covariance = track_b.covariance

    def get_tracks(self):
        return self.tracks

    def get_active_tracks(self):
        return [t for t in self.tracks if t.state_status == TrackState.ACTIVE]

    def get_all_tracks(self):
        return self.tracks

    def get_confirmed_tracks(self):
        confirmed = []
        confirmed.extend([t for t in self.tracks if t.state_status in (TrackState.ACTIVE, TrackState.COASTING)])
        confirmed.extend(self.completed_tracks)
        confirmed.extend(self.all_tracks)
        return confirmed

    def to_dict(self):
        all_confirmed = self.get_confirmed_tracks()
        return {
            "tracks": [t.to_dict() for t in all_confirmed],
            "n_tracks": len(all_confirmed),
            "n_active": len(self.get_active_tracks()),
        }


def _frame_track(track, state, hit):
    """One confirmed track as GET /frame reports it, in the tracker's units.

    `hit` indexes the frame's arrays as they arrived over the socket, before
    any detection was rejected or partitioned out, which is the only indexing
    a consumer holding the same frame can resolve. None where the detection
    was never stamped with one, as in file mode.
    """
    avg_snr = track.total_snr / max(track.n_associated, 1)
    return {
        "id": track.id,
        "state": state,
        "hit": hit,
        "n_associated": track.n_associated,
        "n_missed": track.n_missed,
        "adsb_hex": track.adsb_hex,
        "is_anomalous": False,
        "anomaly_types": [],
        "max_velocity_ms": float(track.max_velocity_ms),
        "born_timestamp": track.birth_timestamp,
        "avg_snr": float(avg_snr) if math.isfinite(avg_snr) else None,
        "shadow_fraction": track.shadow_fraction(),
        "interference_fraction": track.interference_fraction(),
    }
