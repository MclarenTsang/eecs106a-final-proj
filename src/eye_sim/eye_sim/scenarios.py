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
    # The taller near box hides a short box from the camera. LiDAR detects the
    # hidden obstacle while the camera can still track the robot around it.
    'hidden_box': dict(
        arena=(3.0, 2.0),
        boxes=[
            dict(name='b1', cx=0.9, cy=0.6, w=0.3, h=0.5),
            dict(name='b3', cx=2.1, cy=0.7, w=0.3, h=0.6),
            dict(name='b4', cx=0.5, cy=1.5, w=0.3, h=0.3),
            dict(name='front', cx=1.5, cy=0.5, w=0.4, h=0.2, height=0.45),
            dict(name='hidden', cx=1.5, cy=1.35, w=0.3, h=0.3, height=0.15),
        ],
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
    ),
    # The only way to the goal is a 0.34 m gap between two boxes. The robot is 0.21 m wide, but
    # the normal clearance wants 0.36 m: the planner has to squeeze through at the tight
    # clearance (0.31 m) instead of reporting that there is no route.
    'crowded': dict(
        arena=(3.0, 2.0),
        boxes=[
            dict(name='wall_low', cx=1.5, cy=0.415, w=0.2, h=0.83),
            dict(name='wall_high', cx=1.5, cy=1.585, w=0.2, h=0.83),
        ],
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=_DEMO_EYE,
    ),
    # Reachy on the floor: camera 0.25 m up, cannot see over the 0.3 m boxes.
    'low_camera': dict(
        arena=(3.0, 2.0),
        boxes=_REALISTIC_BOXES,
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=dict(height=0.25),
    ),
    # Look for a named object. Same arena, camera and noise as realistic, with three
    # labelled objects well apart. Start it with auto_goal:=false and name one on
    # /eye/goal_object. `goal` is only the fallback when auto_goal is on.
    'search': dict(
        arena=(3.0, 2.0),
        boxes=[
            dict(name='bottle', cx=2.0, cy=1.45, w=0.08, h=0.08, height=0.20, label='bottle'),
            dict(name='backpack', cx=1.1, cy=0.9, w=0.30, h=0.30, label='backpack'),
            dict(name='chair', cx=2.2, cy=0.8, w=0.45, h=0.45, label='chair'),
        ],
        start=(0.3, 0.3, 0.0),
        goal=(2.7, 1.7),
        eye=_DEMO_EYE,
    ),
}
