#!/usr/bin/env python3
"""
ROS entry point for the FAR planner node.

catkin installs this file; the node class lives in node.py.
"""
import os
import sys

_THIS_DIR = os.path.dirname(os.path.realpath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import rospy
from node import PanoramicActiveReconNode


def main():
    PanoramicActiveReconNode()
    rospy.spin()


if __name__ == "__main__":
    main()
