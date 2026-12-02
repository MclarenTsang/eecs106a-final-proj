from setuptools import find_packages, setup

package_name = 'eye_mission'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='EECS C106A Fa26 team',
    maintainer_email='MclarenTsang@users.noreply.github.com',
    description='Voice command perception and mission rehearsal.',
    license='TODO: License declaration',
    entry_points={'console_scripts': ['voice_rehearsal = eye_mission.rehearsal_node:main']},
)
