"""Tag-free obstacle detection: camera image in, occupancy grid in W out.

SKELETON for workstream B (see SPEC 6.5). Nothing here is implemented yet.

Output contract (the planner and the simulator already use it):
    int8 array [ny, nx], row 0 at the arena origin, same as nav_msgs/OccupancyGrid
    0 = free floor, 100 = obstacle, -1 = not seen (outside the view or hidden behind a box)

Suggested steps:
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
FREE, OCCUPIED, UNKNOWN = 0, 100, -1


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
