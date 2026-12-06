"""Stitching: linking a tracker's fragments of one aircraft into a chain by stitch_id. See docs/stitching.md.

Two stitches share one chain state. The ADS-B stitch links fragments carrying the same hex as they are
confirmed. The physics stitch links an ended fragment to the one that continues it from motion alone,
decided once every fragment that could continue it has been seen. ADS-B wins: physics only links ends the
ADS-B stitch has not, and never two fragments that both carry a hex.
"""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import CPI_S, DOPPLER_BLANK_HZ, MEASUREMENT_NOISE_DELAY_KM2, MEASUREMENT_NOISE_RANGE_RATE_KM2
from .history import WINDOW_S as STITCH_WINDOW_S
from .kalman import delay_noise_scale, doppler_to_range_rate, range_rate_to_doppler

MIN_STITCH_LABELS = 2

FIT_WINDOW_S = 10.0
MIN_DETECTIONS = 6
MAX_GAP_S = 45.0
JUMP_KM_PER_S = 0.6
JUMP_KM = 3.0
MAX_DRR_KM_S = 0.1
MAX_ACCEL_KM_S2 = 0.02
THRESHOLD = 75.0
DROP = 2
MANOEUVRE_THRESHOLD = 6.63
TONE_FRACTION = 0.5
MANOEUVRE_SAMPLES = 21
READY_MS = int((MAX_GAP_S + FIT_WINDOW_S) * 1000)


@dataclass
class _Fragment:
    stitch_id: str
    last_ms: int
    track_id: str
    alive: bool = True


@dataclass(frozen=True)
class Window:
    t_ms: tuple
    delay_km: tuple
    doppler_hz: tuple
    snr_db: tuple


@dataclass(frozen=True)
class Snapshot:
    track_id: str
    first_ms: int
    last_ms: int
    interference: float
    window: Window


@dataclass(frozen=True)
class Link:
    prev_id: str
    track_id: str
    stitch_id: str
    rule: str
    score: float
    ref: object = None


@dataclass(frozen=True)
class _Pair:
    score: float
    manoeuvre: float
    outside: int


def snapshot(track, head):
    """A confirmed track's first (head) or last FIT_WINDOW_S of detections, read without changing it."""
    pairs = [(t, m) for t, m in zip(list(track.history["timestamps"]), list(track.history["measurements"])) if m]
    if pairs:
        edge = pairs[0][0] if head else pairs[-1][0]
        pairs = [(t, m) for t, m in pairs if abs(t - edge) <= FIT_WINDOW_S * 1000]
    window = Window(
        tuple(int(t) for t, _ in pairs),
        tuple(float(m["delay"]) for _, m in pairs),
        tuple(float(m["doppler"]) for _, m in pairs),
        tuple(float(m.get("snr", 10.0)) for _, m in pairs),
    )
    return Snapshot(
        track.id, int(track.birth_timestamp), int(track.last_update_ms), track.interference_fraction(), window
    )


def _rows(window, t_ref_s):
    t = np.asarray(window.t_ms, dtype=float) / 1000.0 - t_ref_s
    r = np.asarray(window.delay_km, dtype=float)
    rr = doppler_to_range_rate(np.asarray(window.doppler_hz, dtype=float))
    sd = np.sqrt(MEASUREMENT_NOISE_DELAY_KM2() * delay_noise_scale(window.snr_db))
    return t, r, rr, sd


def _take(block, keep):
    return tuple(x[keep] for x in block)


def _fit(blocks):
    """One cubic r(t) fitted jointly to delay and range rate (r') over every block: coef, cov, chi2, residuals."""
    sr = np.sqrt(MEASUREMENT_NOISE_RANGE_RATE_KM2())
    k = np.arange(4)
    rows, ys = [], []
    for t, r, rr, sd in blocks:
        rows += [t[:, None] ** k / sd[:, None], k * t[:, None] ** np.maximum(k - 1, 0) / sr]
        ys += [r / sd, rr / sr]
    A, y = np.vstack(rows), np.concatenate(ys)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = A @ coef - y
    return coef, np.linalg.pinv(A.T @ A), float(res @ res), res


def _contributions(res, na, nb):
    ra, rb = res[: 2 * na], res[2 * na :]
    return np.concatenate([ra[:na] ** 2 + ra[na:] ** 2, rb[:nb] ** 2 + rb[nb:] ** 2])


def _misfit(a, b):
    xa, xb = _fit([a])[2], _fit([b])[2]
    _, _, xj, res = _fit([a, b])
    return xj - xa - xb, res


def _gp(t):
    return np.array([1.0, t, t * t, t**3])


def _gv(t):
    return np.array([0.0, 1.0, 2 * t, 3 * t * t])


def _assign(rows, cols, cost):
    """One-to-one links minimising total cost, where leaving a fragment unlinked costs THRESHOLD."""
    n, m = len(rows), len(cols)
    big = 1e9
    C = np.full((n + m, m + n), big)
    C[:n, m:] = np.where(np.eye(n) > 0, THRESHOLD, big)
    C[n:, :m] = np.where(np.eye(m) > 0, THRESHOLD, big)
    C[n:, m:] = 0.0
    for (i, j), c in cost.items():
        C[i, j] = c
    r, c = linear_sum_assignment(C)
    return {rows[i]: cols[j] for i, j in zip(r, c) if i < n and j < m and (i, j) in cost}


class Stitcher:
    """Owns the chain state the stitches share. Never mutates a Track: it returns what the tracker applies."""

    def __init__(self):
        self.latest_fragment = OrderedDict()
        self.chain = {}
        self.hexed = {}
        self.predecessor = {}
        self.successor = set()
        self.retired = {}
        self.pending = {}
        self.young = {}
        self._seen = OrderedDict()
        self._pairs = {}

    def clear(self):
        for state in (self.latest_fragment, self.chain, self.hexed, self.predecessor, self.successor):
            state.clear()
        for state in (self.retired, self.pending, self.young, self._seen, self._pairs):
            state.clear()

    def _note(self, track_id, ms):
        self._seen[track_id] = ms
        self._seen.move_to_end(track_id)

    def adsb(self, track):
        """The chain id a confirmed fragment carrying an ADS-B hex should carry; None while undecided.

        Decided once, when the track first has an id and its hex on MIN_STITCH_LABELS detections. The
        previous fragment must have ended before this one began; while it is only coasting the decision
        waits.
        """
        if not (track.id and track.adsb_hex) or track.n_labelled < MIN_STITCH_LABELS:
            return track.stitch_id
        self.hexed[track.id] = track.adsb_hex
        self._note(track.id, track.last_update_ms)
        stitch_id = track.stitch_id
        if stitch_id is None:
            previous = self.latest_fragment.get(track.adsb_hex)
            before = previous is not None and previous.last_ms < track.birth_timestamp
            if before and previous.alive:
                return None
            stitch_id = previous.stitch_id if before else track.id
            if before:
                self.predecessor[track.id] = previous.track_id
                self.successor.add(previous.track_id)
            self.chain[track.id] = stitch_id
        self.latest_fragment[track.adsb_hex] = _Fragment(stitch_id, track.last_update_ms, track.id)
        self.latest_fragment.move_to_end(track.adsb_hex)
        return stitch_id

    def started(self, track_id, first_ms, ref=None):
        self.young[track_id] = [first_ms, None, ref]
        self._note(track_id, first_ms)

    def wants_head(self, track_id):
        entry = self.young.get(track_id)
        return entry is not None and entry[1] is None

    def head(self, snap):
        if self.wants_head(snap.track_id):
            self.young[snap.track_id][1] = snap

    def ended(self, snap):
        self.retired[snap.track_id] = snap.last_ms
        self._note(snap.track_id, snap.last_ms)
        for fragment in self.latest_fragment.values():
            if fragment.track_id == snap.track_id:
                fragment.alive = False
                fragment.last_ms = max(fragment.last_ms, snap.last_ms)
        if len(snap.window.t_ms) >= MIN_DETECTIONS:
            self.pending[snap.track_id] = snap

    def prune(self, now_ms):
        cutoff = now_ms - STITCH_WINDOW_S * 1000
        while self.latest_fragment and next(iter(self.latest_fragment.values())).last_ms < cutoff:
            self.latest_fragment.popitem(last=False)
        while self._seen and next(iter(self._seen.values())) < cutoff:
            track_id, _ = self._seen.popitem(last=False)
            for state in (self.chain, self.hexed, self.predecessor, self.retired):
                state.pop(track_id, None)
            self.successor.discard(track_id)

    def decide(self, now_ms):
        """Physics links for every ended fragment whose candidates are complete, oldest first."""
        links = []
        while True:
            ready = [a for a in self.pending.values() if now_ms - a.last_ms >= READY_MS]
            if not ready:
                break
            a = min(ready, key=lambda s: s.last_ms)
            link = self._decide(a)
            del self.pending[a.track_id]
            if link is not None:
                links.append(link)
        for track_id, (first_ms, _, _) in list(self.young.items()):
            if now_ms - first_ms > READY_MS:
                del self.young[track_id]
        self._pairs = {k: v for k, v in self._pairs.items() if k[0] in self.pending and k[1] in self.young}
        return links

    def _a_ok(self, a):
        return a.track_id not in self.successor and a.interference < TONE_FRACTION

    def _b_ok(self, track_id):
        snap = self.young[track_id][1]
        return (
            snap is not None
            and track_id not in self.predecessor
            and track_id not in self.successor
            and snap.interference < TONE_FRACTION
            and len(snap.window.t_ms) >= MIN_DETECTIONS
        )

    def _pair(self, a, b_id):
        if a.track_id in self.hexed and b_id in self.hexed:
            return None
        key = (a.track_id, b_id)
        if key not in self._pairs:
            self._pairs[key] = self._fit_pair(a, self.young[b_id][1])
        return self._pairs[key]

    def _fit_pair(self, a, b):
        gap_s = (b.first_ms - a.last_ms) / 1000.0
        if not 0.0 < gap_s <= MAX_GAP_S:
            return None
        if abs(b.window.delay_km[0] - a.window.delay_km[-1]) > JUMP_KM_PER_S * gap_s + JUMP_KM:
            return None
        t_ref = (a.last_ms + b.first_ms) / 2000.0
        A, B = _rows(a.window, t_ref), _rows(b.window, t_ref)
        ta, tb = -gap_s / 2.0, gap_s / 2.0
        ca, cva, xa, _ = _fit([A])
        cb, cvb, xb, _ = _fit([B])
        rr_a, rr_b = float(_gv(ta) @ ca), float(_gv(tb) @ cb)
        if abs(rr_b - rr_a) > min(MAX_DRR_KM_S, MAX_ACCEL_KM_S2 * gap_s):
            return None
        _, _, xj, res = _fit([A, B])
        full = xj - xa - xb
        na, nb = len(A[0]), len(B[0])
        keep = np.ones(na + nb, dtype=bool)
        keep[np.argsort(-_contributions(res, na, nb))[:DROP]] = False
        dropped, _ = _misfit(_take(A, keep[:na]), _take(B, keep[na:]))
        manoeuvre = min(
            float((_gp(t) @ ca - _gp(t) @ cb) ** 2 / (_gp(t) @ cva @ _gp(t) + _gp(t) @ cvb @ _gp(t)))
            for t in np.linspace(ta, tb, MANOEUVRE_SAMPLES)
        )
        return _Pair(min(full, dropped), manoeuvre, self._outside_blank(rr_a, rr_b, ta, gap_s))

    @staticmethod
    def _outside_blank(rr_a, rr_b, ta, gap_s):
        """Gap frames whose straight range-rate path from A to B lies beyond the blank.

        None when the blank cannot explain the gap: the blank is unknown, or the gap holds no frame at all.
        """
        blank = DOPPLER_BLANK_HZ()
        if blank is None:
            return None
        frame = CPI_S()
        n = int(np.floor(gap_s / frame + 1e-9)) - 1
        if n <= 0:
            return None
        ts = ta + frame * np.arange(1, n + 1)
        rr = rr_a + (rr_b - rr_a) * (ts - ta) / gap_s
        return int(np.sum(np.abs(range_rate_to_doppler(rr)) > blank))

    def _decide(self, a):
        if not self._a_ok(a):
            return None
        As = [x for x in self.pending.values() if self._a_ok(x)]
        Bs = [b for b in self.young if self._b_ok(b)]
        edges = {}
        for x in As:
            for b in Bs:
                pair = self._pair(x, b)
                if pair is not None and pair.score <= THRESHOLD:
                    edges[(x.track_id, b)] = pair.score
        component_a, component_b, frontier = {a.track_id}, set(), [("a", a.track_id)]
        while frontier:
            side, node = frontier.pop()
            for x, b in edges:
                if side == "a" and x == node and b not in component_b:
                    component_b.add(b)
                    frontier.append(("b", b))
                elif side == "b" and b == node and x not in component_a:
                    component_a.add(x)
                    frontier.append(("a", x))
        if component_b:
            rows, cols = sorted(component_a), sorted(component_b)
            ri, ci = {x: i for i, x in enumerate(rows)}, {b: j for j, b in enumerate(cols)}
            cost = {(ri[x], ci[b]): s for (x, b), s in edges.items() if x in ri and b in ci}
            partner = _assign(rows, cols, cost).get(a.track_id)
            if partner is not None:
                return self._link(a, partner, "continuation", edges[(a.track_id, partner)])
        return self._notch(a, As, Bs)

    def _notch(self, a, As, Bs):
        def fits(x, b):
            pair = self._pair(x, b)
            return pair is not None and pair.outside == 0 and pair.manoeuvre <= MANOEUVRE_THRESHOLD

        candidates = [b for b in Bs if fits(a, b)]
        if len(candidates) != 1 or any(fits(x, candidates[0]) for x in As if x is not a):
            return None
        b = candidates[0]
        return self._link(a, b, "notch", self._pairs[(a.track_id, b)].manoeuvre)

    def _link(self, a, b, rule, score):
        stitch_id = self.chain.get(a.track_id, a.track_id)
        self.chain[b] = stitch_id
        self.predecessor[b] = a.track_id
        self.successor.add(a.track_id)
        first_ms, snap, ref = self.young.pop(b)
        self._note(a.track_id, a.last_ms)
        self._note(b, snap.last_ms)
        for hex_, fragment in self.latest_fragment.items():
            if fragment.track_id == a.track_id:
                self.latest_fragment[hex_] = _Fragment(
                    stitch_id, self.retired.get(b, snap.last_ms), b, alive=b not in self.retired
                )
            elif fragment.stitch_id == b:
                fragment.stitch_id = stitch_id
        return Link(a.track_id, b, stitch_id, rule, float(score), ref)
