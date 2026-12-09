"""Make the RViz config for the live LiDAR view from eye.rviz.

    python3 live_view.py <eye.rviz> <out.rviz>

Keeps the LiDAR map, the scan, the pose and TF; turns off the displays that need the camera
or a goal; and zooms out to the 6 m square that odom_pose.py maps.
"""
import re
import sys

OFF = ('Obstacle grid', 'Costmap', 'Plan', 'Ground truth (sim)', 'Robot fix', 'Camera pose')


def live_view(text):
    head, views = text.split('  Views:', 1)
    displays = re.split(r'(?m)^(?=    - )', head)
    for i, display in enumerate(displays):
        if any(f'Name: {name}\n' in display for name in OFF):
            display = display.replace('Enabled: true', 'Enabled: false')
            displays[i] = re.sub(r'(?m)^      Value: true$', '      Value: false', display)
    views = (views.replace('Scale: 250', 'Scale: 110')
             .replace('X: 1.5\n', 'X: 0\n').replace('Y: 1\n', 'Y: 0\n'))
    return ''.join(displays) + '  Views:' + views


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as src:
        made = live_view(src.read())
    with open(sys.argv[2], 'w', encoding='utf-8') as out:
        out.write(made)
