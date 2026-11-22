from setuptools import find_packages, setup

package_name = 'eye_control'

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
    description='Path tracking for the TurtleBot: pure pursuit, feedback linearization, LiDAR speed scaling.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'controller_node = eye_control.controller_node:main',
        ],
    },
)
