"""TCP server for receiving detection frames from blah2."""

import json
import select
import socket
import sys
import threading

from .config import COVERAGE_ENABLED, DELAY_MAX_KM, LOCATION, get_config
from .control import DEFAULT_HOST as CONTROL_HOST
from .control import DEFAULT_PORT as CONTROL_PORT
from .control import start_control_server
from .coverage import Coverage, Geometry, start_saver
from .history import MAX_POINTS, WINDOW_S, DetectionHistory, TeeEventWriter, start_pruner
from .outside import MAX_BYTES as OUTSIDE_MAX_BYTES
from .outside import OutsideStore, start_writer
from .tracker import Tracker


def process_streaming_frame(tracker, frame):
    """Convert blah2 streaming frame format to detections and process.

    Args:
        tracker: Tracker instance
        frame: Dict with 'timestamp', 'delay', 'doppler', 'snr', 'adsb' arrays
    """
    timestamp = frame["timestamp"]
    delays = frame.get("delay", [])
    dopplers = frame.get("doppler", [])
    snrs = frame.get("snr", [])
    adsb_list = frame.get("adsb", [])

    detections = []
    for idx, (delay, doppler, snr) in enumerate(zip(delays, dopplers, snrs)):
        # frame_index is where this detection sat in the arrays as sent, so
        # GET /frame can name it in terms a holder of the same frame can
        # resolve. The tracker drops and partitions detections before
        # association, so its own indices mean nothing outside it.
        detection = {
            "delay": delay,
            "doppler": doppler,
            "snr": snr,
            "frame_index": idx,
        }
        if adsb_list and idx < len(adsb_list) and adsb_list[idx] is not None:
            detection["adsb"] = adsb_list[idx]
        detections.append(detection)

    tracker.process_frame(detections, timestamp)


# A new peer must never queue behind a dead one, so the backlog is bigger than
# the single slot it used to be.
LISTEN_BACKLOG = 8

# Bounds how long the loop sits in select() with nothing happening, so a
# stop_event is noticed promptly. Nothing else depends on it.
SELECT_TIMEOUT_S = 0.5


def _close(sock):
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _handle_line(line, tracker, tracker_lock):
    """One newline-delimited frame from the detection feed.

    Nothing a peer can send may take the feed down. A frame that is not JSON,
    not an object, or missing the fields process_frame needs is logged and
    dropped: the alternative is one malformed line ending detection ingest
    until the container is restarted.
    """
    line = line.strip()
    if not line:
        return
    try:
        frame = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        print(f"JSON parse error: {e}", file=sys.stderr)
        return
    if not isinstance(frame, dict):
        print("Ignoring non-object frame", file=sys.stderr)
        return
    # A real detection frame never carries a "type" key, so this can never
    # misfire on genuine data.
    if frame.get("type") == "RESET":
        # Kept alongside POST /reset while retina-gui is still the process
        # feeding this socket. It goes when that does: a control message
        # riding in the data stream only works while one process sends both,
        # which is the arrangement being unwound.
        with tracker_lock:
            tracker.reset()
        print("Tracker state reset", file=sys.stderr)
        return
    try:
        with tracker_lock:
            process_streaming_frame(tracker, frame)
    except Exception as e:
        print(f"Dropping unusable frame: {e!r}", file=sys.stderr)


def serve_detections(server, tracker, tracker_lock, stop_event=None):
    """Read detection frames from `server`, newest connection winning.

    Exactly one peer feeds the tracker at a time, and it is whichever
    connected most recently. Two things follow, both of which the old
    accept-one-then-read-to-EOF loop got wrong.

    A peer that vanishes without closing — a killed container, a dropped
    link — leaves a half-open socket that never returns from recv and never
    reaches EOF, so the loop blocked there for as long as the kernel took to
    notice while a new peer sat unserved in a backlog of one. Selecting on
    the listener as well means a new connection is heard immediately,
    whatever state the old one is in. That is the case this exists for: the
    handover from retina-gui to blah2_api is exactly a new peer arriving
    while the old one may still be holding the slot.

    And only one peer should ever be feeding. The tracker does not
    deduplicate, so two senders of the same detections would hand it every
    frame twice at dt=0, and every track twice the evidence it earned.
    Replacing rather than multiplexing makes that unrepresentable.
    """
    conn = None
    buffer = b""

    while stop_event is None or not stop_event.is_set():
        watching = [server] if conn is None else [server, conn]
        try:
            ready, _, _ = select.select(watching, [], [], SELECT_TIMEOUT_S)
        except OSError:
            break  # listener closed underneath us: shutting down

        if server in ready:
            try:
                new_conn, addr = server.accept()
            except OSError:
                continue
            if conn is not None:
                print("Detection feed replaced by a newer connection", file=sys.stderr)
                _close(conn)
                # Whatever is half-read belongs to the peer being replaced.
                buffer = b""
            conn = new_conn
            print(f"Detections connected from {addr}", file=sys.stderr)

        if conn is not None and conn in ready:
            try:
                data = conn.recv(4096)
            except OSError:
                data = b""
            if not data:
                print("Detection feed disconnected", file=sys.stderr)
                _close(conn)
                conn = None
                buffer = b""
                continue

            buffer += data
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                _handle_line(line, tracker, tracker_lock)

    _close(conn)


def run_tcp_server(
    host="0.0.0.0",
    port=3012,
    event_writer=None,
    detection_window=20,
    config=None,
    control_host=CONTROL_HOST,
    control_port=CONTROL_PORT,
    history_window_s=WINDOW_S,
    history_max_points=MAX_POINTS,
    innovation_writer=None,
    anomaly_writer=None,
    coverage_state_path=None,
    outside_store_path=None,
    outside_max_bytes=OUTSIDE_MAX_BYTES,
):
    """Run tracker as TCP server receiving detection frames from blah2.

    Args:
        host: Bind address (default: 0.0.0.0)
        port: TCP port to listen on (default: 3012)
        event_writer: TrackEventWriter for streaming output
        detection_window: Number of detections in sliding window
        config: Configuration dict
        control_host: Bind address for the HTTP control surface
        control_port: Port for the HTTP control surface; 0 disables it
        history_window_s: How much of the recent past to keep in memory
        history_max_points: Hard ceiling per detection class, whatever the rate
        innovation_writer: InnovationWriter for R/Q calibration, or None
        anomaly_writer: AnomalyWriter for anomaly flags, or None
        coverage_state_path: Where the coverage wedge is saved across restarts, or None for memory only
        outside_store_path: SQLite file for tracks that went beyond +/-300 Hz, or None for no store
        outside_max_bytes: Stored payload size past which the oldest records are dropped
    """
    # In memory rather than on disk: it does not need to survive a restart,
    # and the alternative was several hundred megabytes a day onto an SD card.
    history = DetectionHistory(window_s=history_window_s, max_points=history_max_points)

    coverage = None
    if COVERAGE_ENABLED():
        geometry = Geometry.from_location(LOCATION())
        if geometry is None:
            print("Coverage wedge off: no receiver and transmitter location in config", file=sys.stderr)
        coverage = Coverage(geometry, state_path=coverage_state_path, max_differential_km=DELAY_MAX_KM())
        coverage.load()
        start_saver(coverage)

    outside = None
    if outside_store_path:
        outside = OutsideStore(outside_store_path, history, max_bytes=outside_max_bytes)
        start_writer(outside)

    tracker = Tracker(
        # The file's writer deduplicates detections, so it goes first and the
        # history records what was actually written.
        event_writer=TeeEventWriter(event_writer, history, coverage),
        detection_window=detection_window,
        config=config or get_config(),
        detection_sink=history,
        innovation_writer=innovation_writer,
        retire_sink=outside,
        anomaly_writer=anomaly_writer,
    )
    start_pruner(history)

    # Guards every mutation of `tracker`. The frame path has always been
    # single-threaded, so this is uncontended right up until the control
    # surface below can reset from a request thread.
    tracker_lock = threading.Lock()

    if control_port:
        control = start_control_server(
            tracker,
            tracker_lock,
            host=control_host,
            port=control_port,
            history=history,
            coverage=coverage,
            outside=outside,
        )
        print(f"Tracker control on {control_host}:{control.port}", file=sys.stderr)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(LISTEN_BACKLOG)

    print(f"Tracker listening on {host}:{port}", file=sys.stderr)

    serve_detections(server, tracker, tracker_lock)
