"""Detect an object in a calibrated image and rehearse the approach in simulation."""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import run_sim
from inspect_open_target import read_calibration
from stack import CONTROL_PERIOD, Stack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'eye_mission'))
from eye_mission.command_parser import open_target
from eye_mission.mission import Inputs, Mission, State
from eye_mission.open_vision import (DEFAULT_IMAGE_SIZE, IMAGE_SIZES, Owlv2Predictor,
                                    estimate_target, reachable_contact)
from eye_mission.scan import target_range
from eye_mission.speech import transcribe
from eye_sim.simulator import Simulator
from eye_sim.world import Box


def rehearse(name, estimate, seed=0, sound_pan=None):
    """Use the projected object position as a simulated LiDAR target."""
    cfg = run_sim.build_config('realistic')
    if not reachable_contact(estimate, cfg.start, cfg.arena):
        raise ValueError('The detected object has no clear approach from the simulated starting side.')
    target = estimate.contact
    # Supply a small range proxy in the simulator. The image cannot establish what
    # part of the physical object actually crosses Ember's scan plane.
    cfg.boxes.append(Box(name='reach_target', cx=target[0], cy=target[1], w=0.08,
                         h=0.08, height=0.12, visible=False))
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text', help='a typed or previously transcribed command')
    source.add_argument('--audio', type=Path, help='a saved recording')
    parser.add_argument('--speech-model-dir', type=Path, help='local faster-whisper model for --audio')
    parser.add_argument('--vision-model-dir', required=True, type=Path, help='local OWLv2 model')
    parser.add_argument('--image', required=True, type=Path, help='saved image with visible floor contact')
    parser.add_argument('--calibration', required=True, type=Path, help='calibration JSON for this image')
    parser.add_argument('--image-size', type=int, choices=IMAGE_SIZES, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if args.audio and (args.speech_model_dir is None or not args.speech_model_dir.is_dir() or
                       not args.audio.is_file()):
        parser.error('--audio needs an existing recording and --speech-model-dir')
    try:
        transcript = args.text if args.text is not None else transcribe(args.audio, args.speech_model_dir)
        name = open_target(transcript)
        if name is None:
            raise ValueError('Ask for one object, for example: find the blue shoe.')
        image = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'Could not read the image: {args.image}')
        transform, k, distortion, arena = read_calibration(args.calibration, image.shape)
        if arena != run_sim.build_config('realistic').arena:
            raise ValueError('The rehearsal expects calibration in the 3 × 2 m Realistic arena.')
        boxes = Owlv2Predictor(args.vision_model_dir, args.image_size)(image, name)
        estimate = estimate_target(boxes, image, transform, k, distortion, arena=arena, phrase=name)
        if estimate.contact is None:
            print(f'No goal for {name}: {estimate.status.replace("_", " ")}.')
            return 1
        result = rehearse(name, estimate, args.seed)
    except (cv2.error, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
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
    return 0 if arrived else 1


if __name__ == '__main__':
    raise SystemExit(main())
