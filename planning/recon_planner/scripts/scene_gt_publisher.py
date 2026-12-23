#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish ground-truth voxels as a latched PointCloud2 for RViz.

Loads the GT voxel npz produced by gen_scene_gt.py (and optionally an
observation snapshot npz from node.py's obs_dump_file) so they can be overlaid
on the planner's perceived voxels (/recon_planner/occupied etc.). Coordinates
are world ENU (frame=map), voxel centre = (idx + 0.5) * voxel_resolution,
matching perception.

params (~private):
  scene_gt_file     GT npz; empty = not published
  gt_topic          default /recon_planner/scene_gt
  obs_file          optional obs snapshot npz; empty = not published
  obs_topic         default /recon_planner/obs_snapshot
  voxel_resolution  default 1.5 (must match GT and planner)
  frame_id          default map
  republish_period  periodic republish in seconds, for late subscribers; default 2.0
"""
import os
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2

from visualization import make_pointcloud


def _load_centers(path, res):
    d = np.load(path, allow_pickle=False)
    idx = d['idx'].astype(np.float64)
    if 'res' in d:
        res = float(d['res'])
    return (idx + 0.5) * res, res


def main():
    rospy.init_node('scene_gt_publisher')
    res = float(rospy.get_param('~voxel_resolution', 1.5))
    frame = rospy.get_param('~frame_id', 'map')
    gt_file = rospy.get_param('~scene_gt_file', '')
    gt_topic = rospy.get_param('~gt_topic', '/recon_planner/scene_gt')
    obs_file = rospy.get_param('~obs_file', '')
    obs_topic = rospy.get_param('~obs_topic', '/recon_planner/obs_snapshot')
    period = float(rospy.get_param('~republish_period', 2.0))

    clouds = []   # (publisher, centers, intensity_value, name)
    if gt_file and os.path.exists(gt_file):
        c, r = _load_centers(gt_file, res)
        pub = rospy.Publisher(gt_topic, PointCloud2, queue_size=1, latch=True)
        clouds.append((pub, c, 3.0, 'GT'))
        rospy.loginfo("[scene_gt_pub] GT %d voxels (res=%.2f) -> %s", len(c), r, gt_topic)
    else:
        rospy.logwarn("[scene_gt_pub] scene_gt_file empty or missing: %r", gt_file)
    if obs_file and os.path.exists(obs_file):
        c, r = _load_centers(obs_file, res)
        pub = rospy.Publisher(obs_topic, PointCloud2, queue_size=1, latch=True)
        clouds.append((pub, c, 0.0, 'obs'))
        rospy.loginfo("[scene_gt_pub] obs %d voxels -> %s", len(c), obs_topic)

    if not clouds:
        rospy.logwarn("[scene_gt_pub] no point cloud to publish, exiting")
        return

    rate = rospy.Rate(1.0 / max(0.2, period))
    while not rospy.is_shutdown():
        stamp = rospy.Time.now()
        for pub, centers, inten, _ in clouds:
            intens = np.full(len(centers), inten, dtype=np.float32)
            pub.publish(make_pointcloud(centers, frame, stamp, intensities=intens))
        rate.sleep()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
