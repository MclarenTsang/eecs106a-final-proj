import random
import socket

import pytest

import protocol


def test_messages_survive_a_socket_round_trip():
    a, b = socket.socketpair()
    try:
        jpeg = bytes(range(256)) * 16
        a.sendall(protocol.pack({'type': 'frame', 'stamp': 12.5, 'head_yaw': 0.3}, jpeg))
        a.sendall(protocol.pack({'type': 'head_cmd', 'pan': -0.7}))
        header, payload = protocol.receive(b)
        assert header == {'type': 'frame', 'stamp': 12.5, 'head_yaw': 0.3, 'bytes': len(jpeg)}
        assert payload == jpeg
        header, payload = protocol.receive(b)
        assert header['pan'] == -0.7 and payload == b''
    finally:
        a.close()
        b.close()


def test_clock_sync_recovers_the_robots_offset():
    """Robot clock 7.5 s behind, like on 2026-11-22. Uneven network delays both ways."""
    rng = random.Random(0)
    sync = protocol.ClockSync()
    offset = -7.5
    t = 1000.0
    trips = []
    for _ in range(30):
        out, back = rng.uniform(0.002, 0.050), rng.uniform(0.002, 0.050)
        t0 = t
        t1 = t0 + out + offset              # robot's clock when the ping arrives
        t2 = t0 + out + back
        sync.add(t0, t1, t2)
        trips.append(t2 - t0)
        t += 1.0
    assert abs(sync.offset - offset) <= sync.uncertainty + 1e-9
    assert sync.uncertainty == pytest.approx(min(trips) / 2)   # the quickest exchange wins
    assert abs(sync.to_local(5000.0 + offset) - 5000.0) < 0.03


def test_clock_sync_before_any_reply_and_after_a_clock_jump():
    sync = protocol.ClockSync()
    assert not sync.ready
    with pytest.raises(ValueError):
        sync.offset
    sync.add(10.0, 5.0, 9.0)                # reply "before" the request: our clock jumped
    assert not sync.ready


def test_clock_sync_follows_drift_through_its_window():
    sync = protocol.ClockSync(keep=5)
    for i in range(5):
        sync.add(i, i - 7.5 + 0.005, i + 0.01)
    for i in range(5, 10):
        sync.add(i, i - 7.0 + 0.01, i + 0.02)     # clock stepped by 0.5 s, slower replies
    assert sync.offset == pytest.approx(-7.0, abs=0.01)


def test_sync_request_round_trips():
    a, b = socket.socketpair()
    try:
        a.sendall(protocol.sync_request(now=12.25))
        header, payload = protocol.receive(b)
        assert header == {'type': 'sync_req', 't0': 12.25, 'bytes': 0} and payload == b''
    finally:
        a.close()
        b.close()
