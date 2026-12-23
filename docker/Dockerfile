# ROS Noetic runtime for the FAR planner and bridge.
#
# The planner is a set of ROS 1 Noetic packages (Python 3.8). Noetic is packaged
# for Ubuntu 20.04 only, so this image pins that release. The orchestration
# scripts in scripts/ use `docker exec` against a running container named
# far_noetic (override with FAR_DOCKER); a native ROS install is not supported
# by those scripts.
#
# Build (from the repository root):
#   docker build -f docker/Dockerfile -t far_noetic .
#
# Create the output directories and run (host networking is required: the bridge
# talks to the simulator on 41451 and the reconstruction service on 41460, both
# on the host; the container writes captures/ and delivery/ back to host paths):
#   mkdir -p captures delivery
#   docker run -it --name far_noetic --network host --gpus all \
#       -v "$PWD":/root/far_ws/repo \
#       -v "$PWD/captures":/root/far_ws/captures \
#       -v "$PWD/delivery":/root/far_ws/delivery \
#       -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY \
#       far_noetic
#
# Host-side commands (run_far.sh, scripts/host/*) run from the repository root on
# the host and exec into this container. Inside the container:
#   mkdir -p /root/far_ws/src
#   ln -sfn /root/far_ws/repo/planning/recon_planner /root/far_ws/src/recon_planner
#   ln -sfn /root/far_ws/repo/planning/airsim360_bridge /root/far_ws/src/airsim360_bridge
#   cd /root/far_ws && catkin_make
#   ln -sfn /root/far_ws/repo/benchmark_gt /root/far_ws/benchmark_gt
# and optionally build planning/far_core. Captured frames and delivery dumps land
# in the host ./captures and ./delivery directories; the container runs as root,
# so those files are root-owned on the host.
#
# The simulator Python client is vendored under
# planning/airsim360_pythonclient/ in the repository, so no extra mount is
# needed. The launch scripts add it to PYTHONPATH automatically.

FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    ROS_DISTRO=noetic

# Python packages the nodes import, and the toolchain the optional C++ core
# (planning/far_core) is built with. python3-pybind11 is the apt build of what
# `pip install pybind11` would give; it keeps the image buildable without PyPI.
# The Noetic base image pins a snapshot of the ROS apt repository that is no
# longer reachable; all ROS packages we need are already in the base image.
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3-numpy \
        python3-scipy \
        python3-opencv \
        python3-yaml \
        python3-pip \
        python3-pybind11 \
        build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*

# Simulator Python RPC client runtime dependency.
RUN python3 -m pip install --no-cache-dir msgpack msgpack-rpc-python

RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc

WORKDIR /root/far_ws
CMD ["bash"]
