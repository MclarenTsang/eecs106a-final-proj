"""Calibrated image and detections for testing the voice wiring without weights."""
import numpy as np


TARGET = (2.5, 1.5)
BOX = (660., 135., 680., 155.)


def target_frame():
    camera = np.diag([1., -1., -1., 1.])
    camera[:3, 3] = (1.5, 1.0, 1.2)
    intrinsics = np.array([[300., 0, 420.], [0, 300., 280.], [0, 0, 1.]])
    image = np.full((560, 840, 3), 145, np.uint8)
    image[135:156, 660:681] = (255, 0, 0)
    return image, camera, intrinsics
