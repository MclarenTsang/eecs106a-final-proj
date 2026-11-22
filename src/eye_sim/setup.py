from setuptools import find_packages, setup

package_name = 'eye_sim'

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
    description='2D kinematic simulator: unicycle, odometry drift, delayed camera fixes, ray-cast LiDAR.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'sim_node = eye_sim.sim_node:main',
        ],
    },
)
