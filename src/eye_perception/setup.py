import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'eye_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='EECS C106A Fa26 team',
    maintainer_email='MclarenTsang@users.noreply.github.com',
    description='Camera pose from floor anchors, robot pose from body tags, obstacle grid on the floor plane.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'perception_node = eye_perception.perception_node:main',
            'tag_follow_node = eye_perception.tag_follow_node:main',
            'object_goal_node = eye_perception.object_goal_node:main',
        ],
    },
)
