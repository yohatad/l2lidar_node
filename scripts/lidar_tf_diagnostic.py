#!/usr/bin/env python3
"""
L2 Lidar TF Diagnostic
-----------------------
Place Pepper facing a flat wall (~1-2 m away), set RViz fixed frame to
l2lidar_frame, then run this node. It fits planes to the floor and wall
and prints the pitch, roll, and yaw corrections needed for the static TF.

Usage:
    python3 lidar_tf_diagnostic.py

Parameters (ros2 run or set inline):
    floor_z_percentile  - bottom Z% of points treated as floor (default 10)
    wall_x_min          - nearest X distance to consider wall points (default 0.3 m)
    wall_x_max          - farthest X distance to consider wall points (default 3.0 m)
    samples             - number of cloud frames to average before reporting (default 5)
"""

import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import math


def fit_plane(points):
    """Fit a plane to 3D points via SVD. Returns unit normal and centroid."""
    centroid = np.mean(points, axis=0)
    _, _, vt = np.linalg.svd(points - centroid)
    normal = vt[-1]
    return normal, centroid


class LidarTfDiagnostic(Node):

    def __init__(self):
        super().__init__('lidar_tf_diagnostic')

        self.declare_parameter('floor_z_percentile', 10.0)
        self.declare_parameter('wall_x_min', 0.3)
        self.declare_parameter('wall_x_max', 1.0)
        self.declare_parameter('wall_y_range', 0.4)   # ±m around centre — keeps front face only
        self.declare_parameter('samples', 5)

        self._pitch_samples = []
        self._roll_samples  = []
        self._yaw_samples   = []
        self._sample_count  = 0

        self._sub = self.create_subscription(
            PointCloud2,
            '/points',
            self._cloud_cb,
            10)

        self.get_logger().info(
            'Diagnostic node started — face Pepper at a flat wall and wait...')

    # ------------------------------------------------------------------ #
    def _cloud_cb(self, msg: PointCloud2):
        pts = np.array([
            [p[0], p[1], p[2]]
            for p in pc2.read_points(
                msg, field_names=('x', 'y', 'z'), skip_nans=True)
        ])

        if len(pts) < 200:
            return

        floor_z_pct = self.get_parameter('floor_z_percentile').value
        x_min       = self.get_parameter('wall_x_min').value
        x_max       = self.get_parameter('wall_x_max').value
        y_range     = self.get_parameter('wall_y_range').value
        n_samples   = int(self.get_parameter('samples').value)

        # ---- floor points: lowest Z percentile -------------------------
        z_thresh  = np.percentile(pts[:, 2], floor_z_pct)
        floor_pts = pts[pts[:, 2] <= z_thresh]

        # ---- wall/box points: front face only (X band + narrow Y range)
        wall_mask = (
            (pts[:, 0] > x_min) &
            (pts[:, 0] < x_max) &
            (np.abs(pts[:, 1]) < y_range)
        )
        wall_pts = pts[wall_mask]

        if len(floor_pts) < 50:
            self.get_logger().warn(
                f'Only {len(floor_pts)} floor points — try a larger floor_z_percentile')
            return
        if len(wall_pts) < 20:
            self.get_logger().warn(
                f'Only {len(wall_pts)} box/wall points in '
                f'X=[{x_min},{x_max}] m  Y=±{y_range} m — '
                f'centre the box in front or increase wall_y_range / wall_x_max')
            return

        # ---- plane fitting ---------------------------------------------
        floor_normal, _ = fit_plane(floor_pts)
        wall_normal,  wall_centroid = fit_plane(wall_pts)

        # Ensure normals point in the expected directions
        if floor_normal[2] < 0:
            floor_normal = -floor_normal   # Z should point up
        if wall_normal[0] > 0:
            wall_normal = -wall_normal     # wall normal should point toward lidar (-X)

        # ---- corrections -----------------------------------------------
        # pitch: floor tilted front-to-back  (rotation around Y)
        pitch = math.atan2(-floor_normal[0], floor_normal[2])
        # roll:  floor tilted left-to-right  (rotation around X)
        roll  = math.atan2(-floor_normal[1], floor_normal[2])
        # yaw:   wall not perpendicular to X (rotation around Z)
        yaw   = math.atan2(wall_normal[1], -wall_normal[0])

        self._pitch_samples.append(pitch)
        self._roll_samples.append(roll)
        self._yaw_samples.append(yaw)
        self._sample_count += 1

        self.get_logger().info(
            f'Sample {self._sample_count}/{n_samples} — '
            f'pitch={math.degrees(pitch):.2f}°  '
            f'roll={math.degrees(roll):.2f}°  '
            f'yaw={math.degrees(yaw):.2f}°  '
            f'box_dist={abs(wall_centroid[0]):.3f} m  '
            f'({len(wall_pts)} box pts  {len(floor_pts)} floor pts)')

        if self._sample_count < n_samples:
            return

        # ---- average over collected samples ----------------------------
        p_avg = float(np.mean(self._pitch_samples))
        r_avg = float(np.mean(self._roll_samples))
        y_avg = float(np.mean(self._yaw_samples))

        sep = '=' * 60
        self.get_logger().info(
            f'\n{sep}\n'
            f'RESULTS  (averaged over {n_samples} frames)\n'
            f'{sep}\n'
            f'  Pitch correction : {p_avg:.4f} rad  ({math.degrees(p_avg):.2f} deg)\n'
            f'  Roll  correction : {r_avg:.4f} rad  ({math.degrees(r_avg):.2f} deg)\n'
            f'  Yaw   correction : {y_avg:.4f} rad  ({math.degrees(y_avg):.2f} deg)\n'
            f'\n'
            f'Paste into l2lidar.launch.py:\n'
            f"  '--pitch', '{p_avg:.4f}',\n"
            f"  '--roll',  '{r_avg:.4f}',\n"
            f"  '--yaw',   '{y_avg:.4f}',\n"
            f'{sep}')

        # Reset for another run if needed
        self._pitch_samples.clear()
        self._roll_samples.clear()
        self._yaw_samples.clear()
        self._sample_count = 0


# ------------------------------------------------------------------ #
def main():
    rclpy.init()
    node = LidarTfDiagnostic()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
