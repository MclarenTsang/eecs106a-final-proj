"""A recording of sensor data, in one .npz file, that tools/replay.py plays back.

Holds what the stack reads: /odom, /scan, /eye/robot_fix and /eye/obstacle_grid,
each with its arrival time `t` (seconds from the start of the recording), plus
optional extras: the commands that were sent, the true pose (simulator only), where the camera
was and which way it looked (`camera`, for the field map) and a `meta` dict (goal, arena, boxes,
where Reachy stood).

Made by `tools/run_sim.py --record FILE` or, from a ROS bag, by
`tools/bag_to_recording.py`.

Arrival time is when the message reached the laptop. A fix or grid also has a
`stamp`, the time its image was captured. Odometry and scan stamps use their
acquisition time when present, and fall back to arrival time for older files.
"""
import json
from dataclasses import dataclass, field

import numpy as np

STREAMS = {
    # name: per-item fields
    'odom': ('pose', 'twist', 'stamp'),
    'scan': ('ranges', 'stamp'),
    'fix': ('stamp', 'pose', 'cov'),
    'grid': ('stamp', 'data'),
    'cmd': ('cmd',),
    'truth': ('pose',),
    'goal': ('xy',),
    'state': ('stamp', 'pose'),
    'lidar_map': ('stamp', 'data'),
    'camera': ('pose',),               # x, y, yaw of the camera's viewing direction (older files: none)
}


@dataclass
class Recording:
    meta: dict = field(default_factory=dict)
    # Constant per stream. Defaults are the TurtleBot3 LDS and the simulator's grid.
    scan_angle_min: float = 0.0
    scan_angle_increment: float = None     # None: 2 pi / number of beams
    scan_range_min: float = 0.12
    scan_range_max: float = 3.5
    grid_resolution: float = 0.025
    grid_origin: tuple = (0.0, 0.0)

    def __post_init__(self):
        self._seq = 0
        self.data = {name: {'t': [], 'seq': [], **{f: [] for f in fields}}
                     for name, fields in STREAMS.items()}

    def add(self, stream, t, **values):
        d = self.data[stream]
        d['t'].append(float(t))
        d['seq'].append(self._seq)
        self._seq += 1
        if stream in ('odom', 'scan'):
            values.setdefault('stamp', t)
        for key in STREAMS[stream]:
            d[key].append(np.asarray(values[key]))

    def __len__(self):
        return sum(len(d['t']) for d in self.data.values())

    def count(self, stream):
        return len(self.data[stream]['t'])

    def array(self, stream, key):
        values = self.data[stream][key]
        return np.asarray(values) if len(values) else np.zeros((0,))

    def save(self, filename):
        arrays = {}
        for name, d in self.data.items():
            for key, values in d.items():
                if values:
                    arrays[f'{name}.{key}'] = np.asarray(values)
        info = dict(meta=self.meta, scan_angle_min=self.scan_angle_min,
                    scan_angle_increment=self.scan_angle_increment,
                    scan_range_min=self.scan_range_min, scan_range_max=self.scan_range_max,
                    grid_resolution=self.grid_resolution, grid_origin=list(self.grid_origin))
        arrays['info'] = np.array(json.dumps(info))
        np.savez_compressed(filename, **arrays)

    @classmethod
    def load(cls, filename):
        with np.load(filename, allow_pickle=False) as z:
            info = json.loads(str(z['info']))
            rec = cls(meta=info['meta'], scan_angle_min=info['scan_angle_min'],
                      scan_angle_increment=info['scan_angle_increment'],
                      scan_range_min=info['scan_range_min'],
                      scan_range_max=info.get('scan_range_max', 3.5),
                      grid_resolution=info['grid_resolution'],
                      grid_origin=tuple(info['grid_origin']))
            for key in z.files:
                if key == 'info':
                    continue
                name, field_name = key.split('.', 1)
                rec.data[name][field_name] = list(z[key])
            for name in ('odom', 'scan'):
                d = rec.data[name]
                if not d['stamp']:
                    d['stamp'] = list(d['t'])
            rec._seq = 1 + max((max(d['seq']) for d in rec.data.values() if d['seq']), default=-1)
        return rec

    def events(self, streams=('odom', 'scan', 'fix', 'grid', 'goal')):
        """Every item of the given streams in arrival order, as (t, stream, dict of fields).

        Items that arrived at the same time keep the order they were recorded in.
        """
        items = []
        for name in streams:
            d = self.data[name]
            for i, (t, seq) in enumerate(zip(d['t'], d['seq'])):
                items.append((float(t), int(seq), name, i))
        items.sort()
        for t, _, name, i in items:
            d = self.data[name]
            yield t, name, {key: d[key][i] for key in STREAMS[name]}
