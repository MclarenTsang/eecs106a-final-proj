"""Compatibility import for the original robot-side protocol module."""
from reachy_bridge.protocol import (OPERATOR_PORT, PORT, ClockSync, pack, read_exact, receive,
                                    sync_request)

__all__ = ['OPERATOR_PORT', 'PORT', 'ClockSync', 'pack', 'read_exact', 'receive', 'sync_request']
