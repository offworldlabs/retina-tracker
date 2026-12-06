# Stitching

A tracker that only models well-constrained physics breaks a track whenever an
aircraft does something it does not model: crossing the zero-Doppler blank
(docs/zero-doppler-blank.md), dropping below the detection floor for longer than
`n_delete` frames, or manoeuvring hard. Stitching is how those fragments are
shown as one aircraft again, without loosening the filter.

Each fragment keeps its own track id. An id shared between fragments hides
fragmentation, because live_score counts ids per aircraft, and breaks the event
writer, whose high-water mark is per id (PR #31). A stitch adds a link instead.

## The contract

Every event in `events.jsonl` and every track's `meta` in the history stream
(`/events`) carries `stitch_id`: the track id of the first fragment of the chain
this fragment belongs to. An unstitched fragment carries its own id. Consumers
group by `stitch_id` to show one aircraft per chain, and order the fragments of a
chain by time; there is a gap between consecutive fragments, which should be
drawn as a gap rather than joined.

A fragment's `stitch_id` can change once: from its own id to its chain's first
fragment, when the link is decided after the fragment was first reported. The
history's `meta` is replaced on every event, so the next event carries it.
`Track.to_dict` carries it too.

They also carry `stitch_kind`: `"adsb"` or `"physics"` for a fragment linked to a
predecessor, null for one that is not (unstitched, or the first of its chain).

A physics link is decided up to about a minute after its later fragment began, by
which time that fragment may have stopped detecting and will write nothing more,
whether it has ended or is still coasting. The tracker therefore writes one event
for it as soon as the link is decided, with an empty `detections` delta and the
frame's timestamp, so the change still reaches `events.jsonl` and the history's
`meta`. If the fragment has ended and went beyond ±300 Hz, the outside store's
record of it is updated too (docs/outside-store.md), so a stored fragment reads
the same whichever stitch linked it. One still alive is stored with its link when
it ends.

Both stitches live in `retina_tracker/stitch.py`, which owns the chain state they
share and never changes a track itself; the tracker applies what it returns.

## ADS-B stitching

The first kind of stitch, and the one that joins zero-Doppler crossings for
cooperative aircraft: fragments carrying the same ICAO hex are one aircraft.
`Stitcher.adsb` (`retina_tracker/stitch.py`) decides it once per fragment, the
first time the fragment is confirmed and carries its hex on at least
`MIN_STITCH_LABELS` = 2 detections.
It links to that hex's latest fragment if:

- that fragment's last detection came before this fragment's first, so the two
  never overlap; while the earlier one is only coasting the decision waits, and
  if it detects again the newer one starts its own chain;
- and it is still within the history window (`history.WINDOW_S`, 4 h), so a
  chain never names a fragment the history no longer holds.

Two detections rather than one, because labels are attached upstream by a
delay-Doppler match against ADS-B, and a single stray label lands on the wrong
object. On fairforest B on 17 October one did: aircraft a03038 crossed the blank
at 6.4 km, and an object hovering at 7.6 km and -19 Hz picked up one a03038 label
1.2 km from it, which would have stitched it into the aircraft's chain.

Fragments of one hex alive at the same time are never linked. They are a
duplicate track of the aircraft, or one of them carries a wrong label, and
joining them would interleave two tracks in one chain.

### Measured

Replayed on six datasets, the tracker's 4 h history from jn1, fairforest B and
jn2 on 11 and 17 October with ADS-B labels from the same runs. Tracking is
unchanged by stitching (identical to the replay without it); only the links are
new. A crossing is counted when an aircraft's labelled detections change Doppler
sign within 5 minutes.

| Dataset | Aircraft | Fragments per aircraft | Chains per aircraft | Links | Labelled crossings | In one track | In one chain | Implausible links |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jn1 17 Oct | 53 | 1.89 | 1.04 | 45 | 27 | 2 | 26 | 0 |
| ffb 17 Oct | 66 | 2.76 | 1.26 | 99 | 36 | 0 | 32 | 0 |
| jn2 17 Oct | 22 | 1.05 | 1.00 | 1 | 7 | 5 | 6 | 0 |
| jn1 11 Oct | 45 | 1.91 | 1.00 | 41 | 26 | 4 | 26 | 0 |
| ffb 11 Oct | 135 | 2.37 | 1.07 | 175 | 46 | 0 | 45 | 0 |
| jn2 11 Oct | 14 | 1.07 | 1.00 | 1 | 5 | 5 | 5 | 0 |

An implausible link is one whose two ends are further apart in delay than 0.6 km
per second of gap plus 0.5 km, more than any aircraft's bistatic range rate
allows. The median link spans 11-15 s, the crossing or dropout itself; the
longest, 89 min and 2.7 h, are aircraft that left coverage and came back.

Most of fairforest B's remaining extra chains (13 of 17 on 17 October, 6 of 10 on
11 October) are a second fragment of the same hex alive alongside another, which
the overlap rule leaves apart on purpose; most of the rest carry their hex on
fewer than two detections.

Before the two-label and overlap rules, the same replays linked one fragment of
fairforest B 1.29 km in 1 s (the stray label above), and on 11 October put a
5-detection duplicate born during a 1 s gap in its aircraft's track into the
same chain.

## Physics stitching

The second kind of stitch, and the one for aircraft without ADS-B: an ended
fragment is linked to the fragment that continues it, from motion alone. It covers
a blank crossing and a short dropout. A change of range rate over 100 m/s, or
faster than 20 m/s² across the gap, is left to anomaly detection, not stitched.

### The rule

For an ended fragment A and each fragment B that began after it (`Stitcher.decide`):

1. **Candidates.** B's first detection within 45 s of A's last. A's last 10 s and
   B's first 10 s each hold at least 6 detections. The delay jump is at most
   0.6 km/s per second of gap plus 3 km. The range-rate change between A's end
   and B's start is at most 100 m/s, and at most 20 m/s² times the gap
   (`MAX_ACCEL_KM_S2`, about 2 g of bistatic range acceleration; see "Implied
   acceleration" below). A fragment whose interference fraction is
   0.5 or more (built by a CW tone) is never a candidate.
2. **Score.** One cubic range curve r(t) is fitted jointly to delay and range
   rate (r') through both windows and compared with a cubic for each alone,
   weighted by the filter's own measurement noise (docs/measurement-noise.md).
   The extra misfit is the score, or the same after discarding the 2 detections
   that fit worst, whichever is lower. A pair scoring at most 75 can be linked.
3. **Assignment.** Among A's connected candidates, links are chosen one-to-one to
   minimise the total score, where leaving a fragment unlinked costs 75. A takes
   the partner that solution gives it.
4. **Notch pass.** If A is still unlinked, it is linked to a B when exactly one B
   meets it in delay somewhere in the gap (range rate free; chi-square 6.63, 1 dof)
   and a straight range-rate path between them keeps every gap frame inside
   blah2's blank, and no other pending fragment does the same with that B. The
   gap must hold at least one frame: a gap under one second has none, so the
   blank cannot explain it. This is the one case where a change of velocity the
   cubic cannot fit is joined, because the blank explains both the gap and the
   change; the candidate caps above still apply. It needs the blank's half-width
   (`radar.doppler_blank_hz`, read from blah2's `process.detection.minDoppler`);
   unknown, the pass does nothing.

### When it decides

A is decided `MAX_GAP_S + FIT_WINDOW_S` (55 s) after its last detection, when every
fragment that could continue it has started and has its first 10 s. Ended
fragments are decided oldest first and each decision is final, so in a chain A, B,
C the link A to B is made before B to C, and C names A.

### Beside the ADS-B stitch

ADS-B wins, and two different hexes are never joined. A physics link from A to B
is only made when:

- A has no successor yet, and B no predecessor;
- nothing chains from B already, so no other fragment's `stitch_id` changes twice;
- A and B do not both carry a hex (on `MIN_STITCH_LABELS` detections): different
  hexes are two aircraft, and the same hex is the ADS-B stitch's decision.

An unlabelled fragment can therefore be linked into a hex chain, or a hexed
fragment the ADS-B stitch left as a chain head onto an unlabelled one. When a
physics link extends a hex chain, that hex's latest fragment becomes B, so a later
fragment of the aircraft continues the chain from B rather than forking from A.

### Measured

Chosen on the October collection: jn1 (213 MHz, 4.2 days), fairforest B
(213 MHz, 3 days, CW interferer) and jn2 (545 MHz, 44 h), scored against ADS-B.
A fragment's aircraft is the hex on at least half its detections; a looser
"two labels" truth miscounts interferer fragments that pick up stray labels.

| Rule | Correct links | Wrong links | Recall jn1 | Recall ffb |
| --- | --- | --- | --- | --- |
| Cubic misfit <= 75, one candidate each side (first design) | 1,463 | 1 | 0.87 | 0.67 |
| Timing alone: one ends, one starts within 10 s, plausible velocity | 743 | 110 | 0.50 | 0.33 |
| Delay continuous, range rate free (any manoeuvre) | 1,274 | 91 | 0.82 | 0.56 |
| Classical track segment association, process noise across the gap | 1,444-1,562 | 3-14 | 0.85-0.87 | 0.66-0.72 |
| This rule | 1,741 | 1 | 0.96 | 0.81 |

Recall is over consecutive fragments of one hex with a gap of at most 45 s that
are candidates at all. jn2 had too few labelled aircraft to score (3 correct, 0
wrong). The one wrong link is two aircraft on one delay-Doppler curve 6 km apart,
which a single node cannot tell apart from motion; the ADS-B veto blocks it live.
Timing alone fails on a busy node because something ends and something starts
within seconds of each other all the time: on fairforest B a third of such pairs
under 10 s are different aircraft. Assignment instead of refusing ambiguous pairs
and the two-detection discard each added links without a wrong one and without a
tuned constant; the threshold of 75 is unchanged from the first design. The
literature reviewed (track segment association: Yeom, Kirubarajan and Bar-Shalom
2004; Zhang and Bar-Shalom 2011; Raghu et al. 2018) works the same way, and none
of it joins on timing alone.

Replaying the same events through `Stitcher` itself, deciding each fragment as it
becomes ready rather than over the whole dataset at once, gave 413 correct and 0
wrong on jn1, 1,346 and 1 on fairforest B, 3 and 0 on jn2: the same as the
experiment within 18 links. With the ADS-B stitch running too, physics made 1,287
links, almost all between fragments that carry no hex: labelled pairs are the
ADS-B stitch's. Three days of fairforest B replayed in 6.5 s.

Against the links the live ADS-B stitch made, 1,851 physics links were the same
link, 149 (7% of the fragment ends both had a say on) disagreed and are left to
ADS-B, and 1,204 joined fragments neither of which was in any ADS-B chain. Of the
ADS-B links with a gap under 45 s that physics did not make, 1,265 involved a
fragment with fewer than 6 detections in its window.

### Live soak

Run on jn1 (213 MHz) and jn2 (545 MHz) from 3 to 6 December 2026, 70 hours each,
with both stitches live. Live physics links are almost all between fragments
with no hex, because ADS-B wins wherever a hex is present, so accuracy was
measured by replaying the soak's events through `Stitcher` with ADS-B off and
scoring against the same trusted truth as above.

| Node | Fragments | Correct links | Wrong links | Recall | Physics links made live |
| --- | --- | --- | --- | --- | --- |
| jn1 | 3,702 | 417 | 0 | 0.95 (404 of 426) | 309 |
| jn2 | 1,625 | 16 | 0 | 1.00 (15 of 15) | 161 |

Recall uses the October definition (0.96 on jn1 then). Of jn1's 22 misses, 15
fit worse than the threshold allows (scores 80 to 2,200) and 7 lost the
assignment to another fragment. Replaying the soak with both stitches on, deciding
at the same moments the tracker does, reproduces every link the nodes made, ADS-B
and physics, with none extra and none missing. No fragment's `stitch_id` changed
twice and no physics link joined two hexes. Tracker memory held at 93-102 MB once
the 4 h history had filled.

The soak found one fault, fixed since: a link decided while its later fragment was
coasting, or in that fragment's last detection frame, was never written, because
the empty-delta event was only written for a fragment that had already ended. That
was 10 of jn1's 309 links and 4 of jn2's 161; the chain read A to C with B left
out.

The fragments the live stitch joins without any hex are not the population the
truth comes from. On jn1 their median bistatic delay is 5 km and Doppler 34 Hz,
against 21 km and 57 Hz for the ADS-B-confirmed joins, and they fit the joint
cubic less closely (median score 11 against 4). The 0 wrong measured on
aircraft with ADS-B does not carry over to them unexamined.

### Implied acceleration

A link asserts motion across a gap nobody observed. A wrong link with a large
change of range rate in a short gap would read downstream as an impossible
manoeuvre, so on 6 December 2026 every link was measured for the change of range
rate it implies across its gap, divided by the gap. Six datasets were replayed:
jn1, fairforest B and jn2 from October, and both soak nodes.

On ADS-B-confirmed links the largest was 1.81 g (2,151 continuation links, 5
over 1 g) and on the notch pass 0.87 g (44 links). The notch pass had a hole: a
gap under one second holds no frame, so "every gap frame inside the blank" was
true of an empty set, and any two fragments meeting in delay were joined with up
to 100 m/s of change. Live, it joined 72 fragment pairs with no hex, 13 of them
implying over 3 g and up to 17 g, most within 5 km of bistatic delay, and 14
whose Doppler never came near the blank (for example -134 Hz then -249 Hz half a
second later).

Requiring a gap frame and capping the change at 20 m/s² times the gap:

| | Before | After |
| --- | --- | --- |
| Live physics links without a hex | 1,750 | 1,726 |
| Of those, notch links | 72 | 49 |
| Notch links over 1 g / over 3 g | 27 / 13 | 9 / 0 |
| Largest implied acceleration, any live link | 17.3 g | 2.0 g |
| ADS-B-confirmed links (wrong) | 2,196 (1) | 2,194 (1) |
| Labelled blank crossings joined (of 1,050) | 807 | 807 |

The two confirmed links lost were one-second dropouts far from the blank (-22 to
-24 Hz, 75 to 74 Hz) that the old notch pass joined for the wrong reason. Every
labelled blank crossing ends as it did before. Gap frames are still counted by
truncation, as when the rule was chosen: counting by rounding cost 21 labelled
crossings, because timing jitter then adds the frame just before B, whose
straight-line range rate lies just outside the blank. Scripts and results:
`data/calibration/validate/scripts-jumps/anomaly_risk.py`, `out-risk/` and
`out-risk-before/`.

The same check scored the continuation rule where the unlabelled links sit. Every
live link without a hex falls in a delay and Doppler range holding at least 30
ADS-B-confirmed links; 76% are within 10 km of bistatic delay, where 790 confirmed
links had 1 wrong. Of 1,833 candidate pairs between two different aircraft, 3
passed the score, all within 10 km.

## Not yet done

- **UHF.** jn2 is the only UHF node; the soak gave 16 scorable links, all
  correct, still too few to call.
- **Close, slow objects without ADS-B.** Most of what the physics stitch joins
  live has no truth to score against (see the soak above).
- **Fragments with fewer than 6 detections in a window**, the largest group the
  physics stitch cannot judge.
- `Tracker._merge_tracks` (5 s, 5 km, 50 Hz) still merges dead tracks in the
  internal archive, which no consumer reads. It predates stitching.
