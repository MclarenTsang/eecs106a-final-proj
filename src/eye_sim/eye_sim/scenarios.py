"""Named arena setups. Add one here to make it available to the node and the runner.

Keys match SimConfig; `robot`, `lidar` and `eye` override the dataclass defaults.
"""
_REALISTIC_BOXES = [
    dict(name='b1', cx=0.9, cy=0.6, w=0.3, h=0.5),
    dict(name='b2', cx=1.5, cy=1.45, w=0.5, h=0.3),
    dict(name='b3', cx=2.1, cy=0.7, w=0.3, h=0.6),
    dict(name='b4', cx=0.5, cy=1.5, w=0.3, h=0.3),
]

# Use a raised view close to the arena boundary for the nominal demos. The lower, farther
# view in low_camera deliberately leaves a persistent blind spot behind the near box.
_DEMO_EYE = dict(y=-0.25, height=1.8)

SCENARIOS = {
    # Floor tier: small arena, whole thing in one fixed view.
    'floor': dict(
        arena=(2.0, 1.5),
        boxes=[
            dict(name='b1', cx=0.65, cy=0.45, w=0.2, h=0.5),
            dict(name='b2', cx=1.35, cy=1.05, w=0.2, h=0.5),
        ],
        start=(0.25, 0.25, 0.0),
        goal=(1.75, 1.25),
        eye=dict(x=1.0, y=-1.4, mode='fixed'),
    ),
    # Realistic tier: arena wider than one view, head follows the robot.
    'realistic': dict(
        arena=(3.0, 2.0),
        boxes=_REALISTIC_BOXES,
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=_DEMO_EYE,
    ),
    # A box is dropped into the path mid-run.
    'replan': dict(
        arena=(3.0, 2.0),
        boxes=[
            dict(name='b1', cx=0.9, cy=0.6, w=0.3, h=0.5),
            dict(name='b3', cx=2.1, cy=0.7, w=0.3, h=0.6),
            dict(name='b4', cx=0.5, cy=1.5, w=0.3, h=0.3),
            dict(name='drop', cx=2.7, cy=0.3, w=0.3, h=0.3),
        ],
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=_DEMO_EYE,
        events=[dict(t=9.0, move_box=('drop', 1.75, 1.5))],
    ),
    # The eye sees nothing for 3 s mid-run.
    'occlusion': dict(
        arena=(3.0, 2.0),
        boxes=_REALISTIC_BOXES,
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=_DEMO_EYE,
        events=[dict(t=6.0, blackout=3.0)],
    ),
    # A box the eye misses (no tag, say) sits on the planned route. The LiDAR stop
    # halts the robot in front of it; recovery backs off, marks it and replans.
    'stuck': dict(
        arena=(3.0, 2.0),
        boxes=[
            dict(name='b1', cx=0.9, cy=0.6, w=0.3, h=0.5),
            dict(name='b3', cx=2.1, cy=0.7, w=0.3, h=0.6),
            dict(name='b4', cx=0.5, cy=1.5, w=0.3, h=0.3),
            dict(name='ghost', cx=1.55, cy=1.1, w=0.3, h=0.4, visible=False),
        ],
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=_DEMO_EYE,
    ),
    # A box the eye cannot see because another box stands between it and the 0.25 m camera.
    # The eye marks the front box and calls the shadow behind it unknown, so the route runs
    # through the shadow into the hidden box. Only the LiDAR sees it in time.
    'hidden_box': dict(
        arena=(3.0, 2.0),
        boxes=[
            dict(name='b1', cx=0.9, cy=0.6, w=0.3, h=0.5),
            dict(name='b3', cx=2.1, cy=0.7, w=0.3, h=0.6),
            dict(name='b4', cx=0.5, cy=1.5, w=0.3, h=0.3),
            dict(name='front', cx=1.5, cy=0.5, w=0.4, h=0.2),
            dict(name='hidden', cx=1.5, cy=1.35, w=0.3, h=0.3),
        ],
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=dict(height=0.25),
    ),
    # Reachy on the floor: camera 0.25 m up, cannot see over the 0.3 m boxes.
    'low_camera': dict(
        arena=(3.0, 2.0),
        boxes=_REALISTIC_BOXES,
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=dict(height=0.25),
    ),
}
