from setuptools import find_packages, setup

package_name = 'eye_planning'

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
    description='Layered costmap and grid planner (A*).',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'planner_node = eye_planning.planner_node:main',
        ],
    },
)
