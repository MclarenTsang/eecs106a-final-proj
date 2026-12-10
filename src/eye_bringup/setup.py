import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'eye_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    package_data={'eye_bringup': ['*.html']},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.xml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='EECS C106A Fa26 team',
    maintainer_email='MclarenTsang@users.noreply.github.com',
    description='Launch files and shared configuration for the simulator and the real robots.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'reachy_bridge_node = eye_bringup.reachy_bridge_node:main',
            'field_map_node = eye_bringup.field_map_node:main',
        ],
    },
)
