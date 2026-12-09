"""Compatibility import for the original robot-side protocol module."""
from reachy_bridge.protocol import (FRAMES_IN_FLIGHT, OPERATOR_PORT, PORT, ClockSync, frame_request, pack,
                                    read_exact, receive, sync_request)

__all__ = ['FRAMES_IN_FLIGHT', 'OPERATOR_PORT', 'PORT', 'ClockSync', 'frame_request', 'pack', 'read_exact',
           'receive', 'sync_request']
