from setuptools import setup

setup(
    name='reachy_bridge',
    version='0.1.0',
    packages=['reachy_bridge'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/reachy_bridge']),
        ('share/reachy_bridge', ['package.xml']),
    ],
    install_requires=['setuptools'],
    description='Shared Reachy socket protocol for the base station and robot-side tools.',
    license='TODO: License declaration',
)
