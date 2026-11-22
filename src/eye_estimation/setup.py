from setuptools import find_packages, setup

package_name = 'eye_estimation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='EECS C106A Fa26 team',
    maintainer_email='MclarenTsang@users.noreply.github.com',
    description='EKF fusing wheel odometry with camera fixes, and the Reachy head tracker.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'ekf_node = eye_estimation.ekf_node:main',
            'head_tracker_node = eye_estimation.head_tracker_node:main',
        ],
    },
)
