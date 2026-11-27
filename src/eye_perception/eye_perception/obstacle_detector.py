"""Obstacle grids in W: from tagged boxes (B3, done) and from the image alone (B5, skeleton).

tagged_box_grid() is the first tier: each box's tag pose becomes a footprint in the grid.
detect_obstacles() below is the tag-free tier, a SKELETON for workstream B (see SPEC 6.5):
nothing in it is implemented yet.

Output contract (the planner and the simulator already use it):
    int8 array [ny, nx], row 0 at the arena origin, same as nav_msgs/OccupancyGrid
    0 = free floor, 100 = obstacle, -1 = not seen (outside the view or hidden behind a box)

Suggested steps for detect_obstacles:
  1. Homography from the image to the floor plane, from the camera pose and
     intrinsics (or directly from the four floor anchor tags).
  2. Warp the image to a top-down view of the arena at `resolution` m per cell.
  3. Floor model: learn the floor colour from an empty-arena frame; anything
     that does not match is an obstacle. Erode/dilate to remove speckle.
  4. Mask out the robot (its pose is known from the tags) so it is not an obstacle.
  5. Cells outside the image, or behind an obstacle as seen from the camera, are -1.

A box leans away from the camera in the top-down view, so its far side smears
into the cells behind it. That is why step 5 marks them unknown instead of
occupied. The LiDAR layer in the costmap fills them in.
"""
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


def detect_obstacles(image, K, T_world_cam, arena, resolution, robot_xy=None, robot_radius=0.15):
    """Return the obstacle grid for one camera frame.

    image        BGR image (H, W, 3)
    K            3x3 camera matrix
    T_world_cam  4x4 camera pose in W (tag_localizer.camera_from_anchor)
    arena        (width, height) in metres; the grid covers exactly this
    resolution   metres per cell
    robot_xy     robot position to mask out, if known
    """
    raise NotImplementedError('workstream B: see the steps in the module docstring')
