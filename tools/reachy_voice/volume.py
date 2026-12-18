"""Reachy's speaker volume (0-100), through her daemon's API (/api/volume/current, /set).

    vol = ReachyVolume('http://127.0.0.1:8100')   # an ssh tunnel to Reachy's port 8000
    vol.get()        # -> 68
    vol.set(80)      # -> 80
"""
import json
import urllib.error
import urllib.request

STEP = 15                # how much "louder" and "quieter" change it


class VolumeError(Exception):
    pass


class ReachyVolume:

    def __init__(self, base, timeout=2.0):
        self.base = base.rstrip('/')
        self.timeout = timeout

    def _call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method='GET' if data is None else 'POST',
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except (OSError, ValueError) as err:
            raise VolumeError(f"can't reach Reachy's daemon at {self.base} ({err})") from err

    def get(self):
        return int(self._call('/api/volume/current')['volume'])

    def set(self, level):
        level = max(0, min(100, int(round(level))))
        self._call('/api/volume/set', {'volume': level})
        return level
