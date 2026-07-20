#!/usr/bin/env python3
"""
IMU Vibration FFT Analyzer
---------------------------
Records linear acceleration from /imu/data while the platform is stationary,
computes a Welch power spectral density per accel axis, and reports the
dominant vibration peaks (e.g. LiDAR scanner spin rate and its harmonics).
Use the reported frequencies to design notch filters.

Usage:
    python3 imu_vibration_fft.py [--topic /imu/data] [--duration 60] \
        [--out imu_fft] [--nperseg 2048]

Output:
    <out>.png  - PSD plots for x/y/z accel with detected peaks marked
    <out>.npz  - raw timestamps, accel samples, and per-axis PSD arrays
    Printed per-axis peaks and clustered candidate notch frequencies.
"""

import argparse
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from scipy import signal
from sensor_msgs.msg import Imu

AXIS_NAMES = ("x", "y", "z")


class ImuRecorder(Node):

    def __init__(self, topic):
        super().__init__("imu_vibration_recorder")
        self.stamps = []
        self.accel = []
        self.create_subscription(Imu, topic, self._cb, 50)

    def _cb(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        a = msg.linear_acceleration
        self.stamps.append(t)
        self.accel.append((a.x, a.y, a.z))


def record(topic, duration):
    rclpy.init()
    node = ImuRecorder(topic)
    print(f"Recording {duration:.0f}s of {topic} ... keep the platform stationary.")
    start = time.time()
    try:
        while rclpy.ok() and (time.time() - start) < duration:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        print("Interrupted, analyzing whatever was collected so far.")
    stamps = np.array(node.stamps)
    accel = np.array(node.accel)
    node.destroy_node()
    rclpy.shutdown()
    return stamps, accel


def find_axis_peaks(freqs, psd, min_freq=0.5, height_factor=5.0, prominence_factor=3.0, max_peaks=8):
    mask = freqs >= min_freq
    f, p = freqs[mask], psd[mask]
    median_p = np.median(p)
    peaks, props = signal.find_peaks(
        p, height=median_p * height_factor, prominence=median_p * prominence_factor
    )
    order = np.argsort(props["peak_heights"])[::-1][:max_peaks]
    return [(f[i], p[i]) for i in peaks[order]]


def cluster_peaks(per_axis_peaks, tol_hz=0.5):
    """Group peaks that line up across axes into candidate notch frequencies."""
    entries = []
    for axis, peaks in per_axis_peaks.items():
        for f, p in peaks:
            entries.append((f, p, axis))
    entries.sort(key=lambda e: e[0])

    clusters = []
    for f, p, axis in entries:
        if clusters and f - clusters[-1]["freqs"][-1] <= tol_hz:
            clusters[-1]["freqs"].append(f)
            clusters[-1]["weights"].append(p)
            clusters[-1]["axes"].add(axis)
        else:
            clusters.append({"freqs": [f], "weights": [p], "axes": {axis}})

    results = []
    for c in clusters:
        weighted_freq = np.average(c["freqs"], weights=c["weights"])
        results.append((weighted_freq, sorted(c["axes"])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/imu/data")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--out", default="imu_fft")
    parser.add_argument("--nperseg", type=int, default=2048)
    args, _ = parser.parse_known_args()

    stamps, accel = record(args.topic, args.duration)
    n = len(stamps)
    if n < 100:
        print(f"Only collected {n} samples, not enough to analyze. Aborting.")
        sys.exit(1)

    duration_actual = stamps[-1] - stamps[0]
    fs = (n - 1) / duration_actual
    print(f"Collected {n} samples over {duration_actual:.2f}s -> fs ~= {fs:.2f} Hz")

    nperseg = min(args.nperseg, n // 2)
    psd_per_axis = {}
    per_axis_peaks = {}
    for i, axis in enumerate(AXIS_NAMES):
        freqs, psd = signal.welch(accel[:, i], fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
        psd_per_axis[axis] = (freqs, psd)
        peaks = find_axis_peaks(freqs, psd)
        per_axis_peaks[axis] = peaks
        print(f"\nAxis {axis} - top peaks above 0.5 Hz:")
        if not peaks:
            print("  (none found above threshold)")
        for f, p in peaks:
            print(f"  {f:6.2f} Hz   PSD={p:.3e}")

    clusters = cluster_peaks(per_axis_peaks)
    print("\nCandidate notch frequencies (clustered across axes):")
    if not clusters:
        print("  (no consistent peaks found)")
    for f, axes in clusters:
        print(f"  {f:6.2f} Hz   present on: {', '.join(axes)}")

    fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for i, axis in enumerate(AXIS_NAMES):
        freqs, psd = psd_per_axis[axis]
        ax[i].semilogy(freqs, psd)
        for f, p in per_axis_peaks[axis]:
            ax[i].plot(f, p, "ro")
            ax[i].annotate(f"{f:.2f} Hz", (f, p), textcoords="offset points", xytext=(0, 8))
        ax[i].set_ylabel(f"PSD accel_{axis}")
        ax[i].set_xlim(0, fs / 2)
    ax[-1].set_xlabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=150)
    print(f"\nSaved plot to {args.out}.png")

    save_kwargs = {"stamps": stamps, "accel": accel, "fs": fs}
    for axis in AXIS_NAMES:
        freqs, psd = psd_per_axis[axis]
        save_kwargs[f"freqs_{axis}"] = freqs
        save_kwargs[f"psd_{axis}"] = psd
    np.savez(f"{args.out}.npz", **save_kwargs)
    print(f"Saved raw data to {args.out}.npz")


if __name__ == "__main__":
    main()
