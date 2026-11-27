"""Read and write camera.yaml in the ROS camera-info format (what camera_calibration writes).

No ROS: plain YAML. tools/calibrate_camera.py writes it (B1); the Reachy bridge
node (A2) reads it to fill /camera_info.

    cam = load_camera_yaml('src/eye_perception/config/camera.yaml')
    cam['K'], cam['dist'], cam['width'], cam['height']
"""
import numpy as np
import yaml


def _matrix(rows, cols, values):
    return {'rows': rows, 'cols': cols, 'data': [float(v) for v in np.ravel(values)]}


def camera_yaml_text(K, dist, width, height, camera_name='reachy_mini', comments=()):
    """The file's text. `comments` become `# ...` lines at the top (date, resolution, RMS)."""
    K = np.asarray(K, dtype=float).reshape(3, 3)
    dist = np.ravel(np.asarray(dist, dtype=float))
    P = np.hstack([K, np.zeros((3, 1))])
    body = {
        'image_width': int(width),
        'image_height': int(height),
        'camera_name': camera_name,
        'camera_matrix': _matrix(3, 3, K),
        'distortion_model': 'plumb_bob',
        'distortion_coefficients': _matrix(1, len(dist), dist),
        'rectification_matrix': _matrix(3, 3, np.eye(3)),
        'projection_matrix': _matrix(3, 4, P),
    }
    header = ''.join(f'# {line}\n' for line in comments)
    return header + yaml.safe_dump(body, sort_keys=False, default_flow_style=None)


def write_camera_yaml(path, K, dist, width, height, camera_name='reachy_mini', comments=()):
    with open(path, 'w') as f:
        f.write(camera_yaml_text(K, dist, width, height, camera_name, comments))


def load_camera_yaml(path):
    """{'K': 3x3, 'dist': (n,), 'width', 'height', 'distortion_model', 'camera_name'}."""
    with open(path) as f:
        c = yaml.safe_load(f)
    return {
        'K': np.array(c['camera_matrix']['data'], dtype=float).reshape(3, 3),
        'dist': np.array(c['distortion_coefficients']['data'], dtype=float),
        'width': int(c['image_width']),
        'height': int(c['image_height']),
        'distortion_model': c.get('distortion_model', 'plumb_bob'),
        'camera_name': c.get('camera_name', ''),
    }
