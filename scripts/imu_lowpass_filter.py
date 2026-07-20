#!/usr/bin/env python3
"""
IMU Accelerometer Low-Pass + Notch Filter Relay
------------------------------------------------
Subscribes to /imu/data and applies a streaming (causal) cascade of:
  1. A Butterworth low-pass  -> removes the L2 scanner's broadband
     mechanical vibration (~25-120 Hz).
  2. Two IIR notches         -> remove the residual structural-resonance
     lines that survive the low-pass (default 12.9 Hz and 17.2 Hz, seen
     on all three accel axes in imu_vibration_fft.py output).

The platform's actual motion (<~10 Hz) is preserved. Gyroscope and
orientation fields are passed through unchanged.

Usage:
    python3 imu_lowpass_notch_filter.py \
        [--cutoff 15.0] [--fs 251.73] [--order 4] \
        [--notch 12.91 --notch 17.20] [--notch-q 12.0] \
        [--in-topic /imu/data] [--out-topic /imu/data_filtered]

To disable notching entirely, pass --no-notch (low-pass only, original
behaviour).

After verifying with imu_vibration_fft.py --topic /imu/data_filtered that
the 12.9/17.2 Hz peaks are gone, point FAST-LIO's imu_topic at
/imu/data_filtered and set acc_cov back to ~1.0.
"""
import argparse

import numpy as np
import rclpy
from rclpy.node import Node
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi
from sensor_msgs.msg import Imu

AXES = ("x", "y", "z")


def build_sos(cutoff, fs, order, notch_freqs, notch_q, use_notch):
    """Cascade low-pass and notch sections into a single SOS array."""
    sections = [butter(order, cutoff, btype="low", fs=fs, output="sos")]
    if use_notch:
        for f0 in notch_freqs:
            if f0 <= 0.0 or f0 >= fs / 2.0:
                continue  # skip invalid / out-of-Nyquist requests
            b, a = iirnotch(f0, Q=notch_q, fs=fs)
            sections.append(tf2sos(b, a))
    return np.vstack(sections)


class ImuFilter(Node):
    def __init__(self, cutoff, fs, order, notch_freqs, notch_q,
                 use_notch, in_topic, out_topic):
        super().__init__("imu_filter")
        self.sos = build_sos(cutoff, fs, order, notch_freqs, notch_q, use_notch)
        # One independent filter-state vector per axis.
        self.zi = None
        self.pub = self.create_publisher(Imu, out_topic, 10)
        self.create_subscription(Imu, in_topic, self._cb, 50)

        notch_desc = (
            "off" if not use_notch
            else ", ".join(f"{f:.2f}Hz" for f in notch_freqs) + f" (Q={notch_q})"
        )
        self.get_logger().info(
            f"IMU filter: {order}th-order LP cutoff={cutoff}Hz, "
            f"notches={notch_desc}, fs={fs}Hz | "
            f"{in_topic} -> {out_topic} (accel only, gyro passed through)"
        )

    def _cb(self, msg):
        accel = (
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        )
        if self.zi is None:
            # Initialize each axis's cascade state to its first sample so the
            # filter starts at steady state (no startup transient that would
            # otherwise look like a big fake acceleration into FAST-LIO).
            base_zi = sosfilt_zi(self.sos)  # shape (n_sections, 2)
            self.zi = [base_zi * value for value in accel]

        filtered = []
        for i, value in enumerate(accel):
            y, self.zi[i] = sosfilt(self.sos, [value], zi=self.zi[i])
            filtered.append(float(y[0]))

        (msg.linear_acceleration.x,
         msg.linear_acceleration.y,
         msg.linear_acceleration.z) = filtered
        self.pub.publish(msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--fs", type=float, default=251.73)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument(
        "--notch", type=float, action="append", default=None,
        help="Notch frequency in Hz; repeat for multiple "
             "(default: 12.91 and 17.20).")
    parser.add_argument("--notch-q", type=float, default=12.0)
    parser.add_argument("--no-notch", action="store_true",
                        help="Disable notches (low-pass only).")
    parser.add_argument("--in-topic", default="/imu/data")
    parser.add_argument("--out-topic", default="/imu/data_filtered")
    args, ros_args = parser.parse_known_args()

    notch_freqs = args.notch if args.notch is not None else [12.91, 17.20]

    rclpy.init(args=ros_args)
    node = ImuFilter(
        args.cutoff, args.fs, args.order, notch_freqs, args.notch_q,
        not args.no_notch, args.in_topic, args.out_topic,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()