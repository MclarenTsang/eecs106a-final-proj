FROM ros:humble-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-rviz2 ros-humble-rmw-fastrtps-cpp python3-numpy python3-yaml \
      libgl1-mesa-dri mesa-utils \
    && rm -rf /var/lib/apt/lists/*
