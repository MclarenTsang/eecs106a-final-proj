"""Project tagged footprints and tag-free obstacle contact edges onto the floor grid."""
import cv2
import numpy as np

from eye_perception.tag_localizer import planar_pose

FREE, OCCUPIED, UNKNOWN = 0, 100, -1


def tagged_box_grid(box_poses, boxes, arena, resolution, seen=None):
    """The obstacle grid for tagged boxes: footprints 100, seen floor 0, the rest -1.

    box_poses   {id: T_world_box} (tag_pipeline FrameResult.boxes). Only the yaw is used, so a
                slightly tipped pose solve does not skew the footprint.
    boxes       {id: {'w', 'h', ...}} footprint along the box's x and y axes, in metres
                (tag_pipeline.load_tags)
    arena       (width, height) in metres; the grid covers exactly this, origin at (0, 0)
    resolution  metres per cell
    seen        bool [ny, nx], True where the camera sees the floor. None: all of it.

    A cell is blocked if its centre is inside a footprint. Parts of a box outside the arena
    are clipped.
    """
    nx, ny = (int(round(a / resolution)) for a in arena)
    grid = np.full((ny, nx), FREE if seen is None else UNKNOWN, dtype=np.int8)
    if seen is not None:
        grid[np.asarray(seen, dtype=bool)] = FREE
    xs = (np.arange(nx) + 0.5) * resolution
    ys = (np.arange(ny) + 0.5) * resolution
    X, Y = np.meshgrid(xs, ys)
    for i, T in box_poses.items():
        x, y, yaw = planar_pose(T)
        c, s = np.cos(yaw), np.sin(yaw)
        u = c * (X - x) + s * (Y - y)             # cell centres in the box frame
        v = -s * (X - x) + c * (Y - y)
        grid[(np.abs(u) <= boxes[i]['w'] / 2) & (np.abs(v) <= boxes[i]['h'] / 2)] = OCCUPIED
    return grid



def floor_model(reference):
    """Estimate a robust Lab colour model from a crop of unobstructed floor."""
    pixels = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    median = np.median(pixels, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(pixels - median), axis=0), [9, 5, 5])
    return median, scale


def floor_cells(shape, resolution):
    y, x = np.indices(shape, dtype=float)
    return np.stack(((x + 0.5) * resolution, (y + 0.5) * resolution, np.zeros(shape)), axis=-1)


def foreground_contacts(image, model, ignore_tags):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    median, scale = model
    mask = (np.linalg.norm((lab - median) / scale, axis=-1) > 4).astype(np.uint8)
    for corners in ignore_tags:
        center = np.mean(corners, axis=0)
        outline = center + 1.35 * (corners - center)
        cv2.fillConvexPoly(mask, np.rint(outline).astype(np.int32), 0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    contacts = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 36 or h < 5 or y + h >= image.shape[0]:
            continue                         # no visible contact edge in a clipped component
        component = labels[y:y + h, x:x + w] == i
        columns = np.flatnonzero(component.any(axis=0))
        bottom = y + h - 1 - np.argmax(component[::-1, columns], axis=0)
        grounded = bottom >= bottom.max() - max(6, h * 0.35)
        contacts.append(np.column_stack((x + columns[grounded], bottom[grounded])).astype(float))
    return contacts


def detect_obstacles(image, K, T_world_cam, arena, resolution, robot_xy=None, robot_radius=0.15,
                     *, model=None, dist=None, tagged=None, ignore_tags=()):
    """Return free/occupied/unknown cells. Colour segmentation requires a floor model.

    Tagged footprints are merged before tracing shadows. With no model, only the
    tagged footprints and the camera's visible floor contribute.
    """
    nx, ny = (int(round(a / resolution)) for a in arena)
    cells = floor_cells((ny, nx), resolution)
    rotation, camera = T_world_cam[:3, :3], T_world_cam[:3, 3]
    camera_points = (cells - camera) @ rotation
    front = camera_points[..., 2] > 0.01
    visible = np.zeros((ny, nx), dtype=bool)
    if np.any(front):
        pixels, _ = cv2.projectPoints(camera_points[front], np.zeros(3), np.zeros(3), K, dist)
        u, v = pixels.reshape(-1, 2).T
        visible[front] = (u >= 0) & (v >= 0) & (u < image.shape[1]) & (v < image.shape[0])

    occupied = np.zeros((ny, nx), dtype=bool) if tagged is None else tagged == OCCUPIED
    if model is not None:
        for contacts in foreground_contacts(image, model, ignore_tags):
            rays = cv2.undistortPoints(contacts.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
            rays = np.column_stack((rays, np.ones(len(rays)))) @ rotation.T
            downward = rays[:, 2] < -1e-6
            rays = rays[downward]
            xy = camera[:2] - camera[2] * rays[:, :2] / rays[:, 2, None]
            in_arena = ((xy >= 0) & (xy < [nx * resolution, ny * resolution])).all(axis=1)
            if robot_xy is not None and len(xy):
                near_robot = np.linalg.norm(xy - robot_xy, axis=1) <= robot_radius
                if np.count_nonzero(near_robot) > len(xy) / 2:
                    continue
                in_arena &= ~near_robot
            x, y = np.floor(xy[in_arena] / resolution).astype(int).T
            occupied[y, x] = True

    dx, dy = np.moveaxis(cells[..., :2] - camera[:2], -1, 0)
    ranges = np.hypot(dx, dy)
    n_angles = 720
    angles = (np.arctan2(dy, dx) + np.pi) * n_angles / (2 * np.pi)
    sectors = np.floor(angles).astype(int) % n_angles
    horizon = np.full(n_angles, np.inf)
    # Represent a cell by its circumscribed circle to cover gaps between adjacent rays.
    radius = resolution / np.sqrt(2)
    for angle, distance in zip(angles[occupied], ranges[occupied]):
        span = np.arcsin(min(1.0, radius / max(distance, radius))) * n_angles / (2 * np.pi)
        bins = np.arange(int(np.floor(angle - span)), int(np.floor(angle + span)) + 1) % n_angles
        horizon[bins] = np.minimum(horizon[bins], distance + radius)
    grid = np.full((ny, nx), UNKNOWN, dtype=np.int8)
    grid[visible & (ranges <= horizon[sectors])] = FREE
    grid[occupied] = OCCUPIED
    return grid
