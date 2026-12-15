"""Compatibility import for the original robot-side protocol module."""
from reachy_bridge.protocol import (AUDIO_CHUNK, AUDIO_PORT, AUDIO_RATE, FRAMES_IN_FLIGHT, PORT,
                                    ClockSync, frame_request, pack, read_exact, receive,
                                    say_request, sync_request)

__all__ = ['AUDIO_CHUNK', 'AUDIO_PORT', 'AUDIO_RATE', 'FRAMES_IN_FLIGHT', 'PORT', 'ClockSync',
           'frame_request', 'pack', 'read_exact', 'receive', 'say_request', 'sync_request']
