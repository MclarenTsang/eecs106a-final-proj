"""Run the Reach mission without hardware using a transcript or a saved recording."""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import run_sim
from stack import CONTROL_PERIOD, Stack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'eye_mission'))
from eye_mission.mission import Inputs, Mission, State
from eye_mission.scan import target_range
from eye_mission.speech import transcribe
from eye_mission.target_detector import TARGETS, locate, spoken_target
from eye_sim.simulator import Simulator
from eye_sim.world import Box


TARGET = (2.5, 1.5)
RADIUS = 0.04


def scene_image(name):
    """A calibrated overhead test image with the same object position as the simulator."""
    camera = np.diag([1., -1., -1., 1.])
    camera[:3, 3] = (1.5, 1.0, 1.2)
    intrinsics = np.array([[300., 0, 420.], [0, 300., 280.], [0, 0, 1.]])
    image = np.full((560, 840, 3), 145, np.uint8)
    colour, shape = name.split()
    ink = (0, 0, 255) if colour == 'red' else (255, 0, 0)
    depth = camera[2, 3] - (RADIUS if shape == 'ball' else 0.0)
    x = round(420 + 300 * (TARGET[0] - camera[0, 3]) / depth)
    y = round(280 - 300 * (TARGET[1] - camera[1, 3]) / depth)
    size = round(300 * RADIUS / depth)
    if shape == 'ball':
        cv2.circle(image, (x, y), size, ink, -1)
    else:
        cv2.rectangle(image, (x - size, y - 2 * size), (x + size, y), ink, -1)
    return image, camera, intrinsics


def rehearse(text, seed=0, sound_pan=None):
    name = spoken_target(text)
    if name is None:
        raise ValueError('say one of: ' + ', '.join(TARGETS))
    image, camera, intrinsics = scene_image(name)
    target = locate(image, name, camera, intrinsics, ball_radius=RADIUS)
    cfg = run_sim.build_config('realistic')
    # The box is a range target for the simulated scanner. The mission's position
    # measurement comes from the image, while the navigation camera omits the object.
    cfg.boxes.append(Box(name='reach_target', cx=TARGET[0], cy=TARGET[1], w=2 * RADIUS,
                         h=2 * RADIUS, height=0.12, visible=False))
    sim = Simulator(cfg, seed)
    nav = Stack(None, robot_radius=cfg.robot.radius)
    mission = Mission()
    started, settled = False, False
    last_scan = None
    command, next_control = None, 0.0
    states = [State.IDLE]
    goals, reports = [], []
    while sim.t < 65.0 and not settled:
        out = sim.step(command)
        command = None
        if out.odom is not None:
            nav.on_odom(out.odom.pose, out.odom.stamp, arrival=out.t)
        for fix in out.fixes:
            nav.on_fix(fix.pose, fix.cov, fix.stamp, arrival=out.t)
        if out.scan is not None:
            last_scan = out.scan
            nav.on_scan(out.scan.ranges, range_min=cfg.lidar.range_min,
                        range_max=cfg.lidar.range_max, stamp=out.scan.stamp, arrival=out.t)
        if out.grid is not None:
            nav.on_grid(out.grid.data, out.grid.resolution, out.grid.origin)
        if not nav.ekf.ready or sim.t < next_control:
            continue
        next_control = sim.t + CONTROL_PERIOD
        pose = tuple(nav.ekf.x)
        requested = name if not started and sim.t >= 1.0 else None
        started |= requested is not None
        reading = None
        if last_scan is not None and out.t - last_scan.stamp <= 0.25:
            reading = target_range(last_scan.ranges, 0.0, 2 * math.pi / len(last_scan.ranges),
                                   cfg.lidar.range_min, cfg.lidar.range_max, pose, mission.target)
        result = mission.step(Inputs(sim.t, command=requested, sound_pan=sound_pan,
                                     target=target if sim.t >= 4.0 else None, pose=pose,
                                     lidar_range=reading, path_empty=not nav.points))
        if mission.state != states[-1]:
            states.append(mission.state)
        if result.goal is not None and not goals:
            goals.append(result.goal)
            nav.goal = np.array(result.goal)
            nav.replan()
        if result.say:
            reports.append(result.say)
            nav.goal = nav.cells = nav.points = None
            nav.ctrl.set_path(None)
        command = nav.control(sim.t)
        settled = started and mission.state is State.IDLE
    return dict(target=target, goal=goals[-1] if goals else None, states=states, reports=reports,
                truth=tuple(out.truth), collided=sim.robot.collided)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text', help='a typed or previously transcribed command')
    source.add_argument('--audio', type=Path, help='a saved recording')
    parser.add_argument('--model-dir', type=Path, help='local faster-whisper model for --audio')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.audio and (args.model_dir is None or not args.model_dir.is_dir() or not args.audio.is_file()):
        parser.error('--audio needs an existing recording and --model-dir')
    try:
        transcript = args.text if args.text is not None else transcribe(args.audio, args.model_dir)
        result = rehearse(transcript, args.seed)
    except (RuntimeError, ValueError) as exc:
        parser.exit(2, f'{exc}\n')
    print('Transcript:', transcript)
    print('States:', ' -> '.join(state.value for state in result['states']))
    if result['goal'] is not None:
        print(f"Distance from approach: {math.dist(result['truth'][:2], result['goal']):.3f} m")
    for report in result['reports']:
        print(report)
    arrived = (result['goal'] is not None and not result['collided'] and
               math.dist(result['truth'][:2], result['goal']) < run_sim.SUCCESS_RADIUS and
               any(report.startswith('I am at') for report in result['reports']))
    raise SystemExit(0 if arrived else 1)


if __name__ == '__main__':
    main()
