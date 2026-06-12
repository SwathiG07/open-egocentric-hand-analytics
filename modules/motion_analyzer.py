import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.live_stream import emit_live_metric

class MotionAnalyzer:
    """Computes velocity, acceleration, and pseudo-IMU signals from tracking trajectories."""

    def __init__(self, config: Config):
        self.config = config
        
    def _calc_derivatives(self, x, y, dt):
        n = len(x)
        dx = np.zeros(n)
        dy = np.zeros(n)
        if n < 2: return dx, dy
        
        # Forward diff at start
        dx[0] = (x[1] - x[0]) / dt
        dy[0] = (y[1] - y[0]) / dt
        # Backward diff at end
        dx[-1] = (x[-1] - x[-2]) / dt
        dy[-1] = (y[-1] - y[-2]) / dt
        
        if n > 2:
            # Central diff for interior
            dx[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
            dy[1:-1] = (y[2:] - y[:-2]) / (2 * dt)
            
        return dx, dy

    def _lowpass_filter(self, data, cutoff, fs, order=2):
        n = len(data)
        if n <= 3 * (order + 1):
            return data
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        if normal_cutoff >= 1.0:
            return data
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        y = filtfilt(b, a, data)
        return y

    def analyze(self, trajectories_path: str, metadata: dict, hand_keypoints_path: str = None):
        print("  Loading trajectories for motion analysis...")
        with open(trajectories_path, "r") as f:
            traj_data = json.load(f)
            
        total_frames = traj_data.get("total_frames", metadata.get("total_frames", 0))
        if total_frames == 0:
            print("  Warning: No frames found.")
            return None, None
            
        fps = metadata.get("fps", 30.0)
        dt = 1.0 / fps
        
        # Load hand keypoints if provided for angular calculations
        hand_angles = {"left": [None]*total_frames, "right": [None]*total_frames}
        if hand_keypoints_path and os.path.isfile(hand_keypoints_path):
            with open(hand_keypoints_path, "r") as f:
                kp_data = json.load(f)
            for frame in kp_data.get("frames", []):
                fid = frame["frame_id"]
                for hand in frame.get("hands", []):
                    hid = hand.get("hand_id")
                    if hid not in hand_angles: continue
                    w = None
                    idx = None
                    for kp in hand.get("keypoints_2d", []):
                        if kp["id"] == 0: w = kp
                        if kp["id"] == 8: idx = kp
                    if w and idx:
                        ang = math.atan2(idx["y"] - w["y"], idx["x"] - w["x"])
                        hand_angles[hid][fid] = ang

        motion_stats_output = {
            "fps": fps,
            "dt_seconds": round(dt, 4),
            "hands": {}
        }
        
        pseudo_imu_output = {
            "pseudo_imu_disclaimer": "These signals are mathematically derived from 2D image-space trajectories, not from physical IMU sensors. They are approximations only and should not be treated as equivalent to real accelerometer or gyroscope data.",
            "hands": {}
        }
        
        hands_data = traj_data.get("hands", {})
        
        for hid in ["left", "right"]:
            if hid not in hands_data:
                continue
                
            hand_traj = hands_data[hid]
            
            # Initialize fixed-size arrays mapped to frame_id
            velocity = [None] * total_frames
            acceleration = [None] * total_frames
            speed = [None] * total_frames
            
            p_acc_x = [None] * total_frames
            p_acc_y = [None] * total_frames
            p_acc_mag = [None] * total_frames
            p_jerk = [None] * total_frames
            p_ang_vel = [None] * total_frames
            
            total_dist = 0.0
            
            for seg in hand_traj.get("segments", []):
                pts = seg.get("points_smoothed", [])
                total_dist += seg.get("total_distance_normalized", 0.0)
                
                n_pts = len(pts)
                if n_pts < 2:
                    continue
                    
                fids = [pt["frame_id"] for pt in pts]
                xs = np.array([pt["x"] for pt in pts])
                ys = np.array([pt["y"] for pt in pts])
                
                vx, vy = self._calc_derivatives(xs, ys, dt)
                spd = np.sqrt(vx**2 + vy**2)
                
                ax, ay = self._calc_derivatives(vx, vy, dt)
                amag = np.sqrt(ax**2 + ay**2)
                
                lp_ax = self._lowpass_filter(ax, cutoff=5, fs=fps)
                lp_ay = self._lowpass_filter(ay, cutoff=5, fs=fps)
                lp_amag = np.sqrt(lp_ax**2 + lp_ay**2)
                
                jerk, _ = self._calc_derivatives(lp_amag, np.zeros_like(lp_amag), dt)
                
                # Angular velocity
                angles_seg = []
                valid_idx = []
                for i, fid in enumerate(fids):
                    ang = hand_angles[hid][fid]
                    if ang is not None:
                        angles_seg.append(ang)
                        valid_idx.append(i)
                    else:
                        angles_seg.append(0.0)
                        
                if len(valid_idx) >= 2:
                    seg_x = np.arange(n_pts)
                    interp_angles = np.interp(seg_x, valid_idx, [angles_seg[i] for i in valid_idx])
                    unwrapped = np.unwrap(interp_angles)
                    ang_vel, _ = self._calc_derivatives(unwrapped, np.zeros_like(unwrapped), dt)
                else:
                    ang_vel = np.zeros(n_pts)
                    
                # Populate global arrays
                for i, fid in enumerate(fids):
                    velocity[fid] = {"x": round(float(vx[i]), 4), "y": round(float(vy[i]), 4)}
                    acceleration[fid] = {"x": round(float(ax[i]), 4), "y": round(float(ay[i]), 4)}
                    speed[fid] = round(float(spd[i]), 4)
                    
                    p_acc_x[fid] = round(float(lp_ax[i]), 4)
                    p_acc_y[fid] = round(float(lp_ay[i]), 4)
                    p_acc_mag[fid] = round(float(lp_amag[i]), 4)
                    p_jerk[fid] = round(float(jerk[i]), 4)
                    p_ang_vel[fid] = round(float(ang_vel[i]), 4)
                    
            # Compute Statistics
            valid_speeds = [s for s in speed if s is not None]
            if valid_speeds:
                mean_spd = float(np.mean(valid_speeds))
                max_spd = float(np.max(valid_speeds))
                std_spd = float(np.std(valid_speeds))
            else:
                mean_spd = max_spd = std_spd = 0.0
                
            valid_amags = [np.sqrt(a["x"]**2 + a["y"]**2) for a in acceleration if a is not None]
            if valid_amags:
                mean_acc = float(np.mean(valid_amags))
                max_acc = float(np.max(valid_amags))
            else:
                mean_acc = max_acc = 0.0
                
            movement_periods = []
            rest_periods = []
            in_movement = False
            in_rest = False
            start_mov = None
            start_rest = None
            
            for f in range(total_frames):
                s = speed[f]
                
                # Movement
                if s is not None and s > 0.01:
                    if not in_movement:
                        in_movement = True
                        start_mov = f
                else:
                    if in_movement:
                        in_movement = False
                        movement_periods.append({"start_frame": start_mov, "end_frame": f-1})
                        
                # Rest
                if s is not None and s <= 0.01:
                    if not in_rest:
                        in_rest = True
                        start_rest = f
                else:
                    if in_rest:
                        in_rest = False
                        rest_periods.append({"start_frame": start_rest, "end_frame": f-1})
                        
            if in_movement:
                movement_periods.append({"start_frame": start_mov, "end_frame": total_frames-1})
            if in_rest:
                rest_periods.append({"start_frame": start_rest, "end_frame": total_frames-1})
                
            mov_frames = sum((p["end_frame"] - p["start_frame"] + 1) for p in movement_periods)
            motion_ratio = mov_frames / total_frames if total_frames > 0 else 0.0
            
            stats = {
                "mean_speed": round(mean_spd, 4),
                "max_speed": round(max_spd, 4),
                "std_speed": round(std_spd, 4),
                "mean_acceleration": round(mean_acc, 4),
                "max_acceleration": round(max_acc, 4),
                "total_distance": round(total_dist, 4),
                "motion_ratio": round(motion_ratio, 4)
            }
            
            motion_stats_output["hands"][hid] = {
                "statistics": stats,
                "movement_periods": movement_periods,
                "rest_periods": rest_periods,
                "speed": speed,
                "velocity": velocity,
                "acceleration": acceleration
            }
            
            pseudo_imu_output["hands"][hid] = {
                "pseudo_accel_x": p_acc_x,
                "pseudo_accel_y": p_acc_y,
                "pseudo_accel_magnitude": p_acc_mag,
                "pseudo_jerk": p_jerk,
                "pseudo_angular_velocity": p_ang_vel
            }

        out_stats = os.path.join(self.config.output_dir, "motion_statistics.json")
        out_imu = os.path.join(self.config.output_dir, "pseudo_imu.json")
        
        with open(out_stats, "w") as f:
            json.dump(motion_stats_output, f, indent=2)
            
        with open(out_imu, "w") as f:
            json.dump(pseudo_imu_output, f, indent=2)

        for hid in ["left", "right"]:
            hand_stats = motion_stats_output["hands"].get(hid, {})
            stats = hand_stats.get("statistics", {})
            emit_live_metric(
                "Motion Analyzer",
                "motion",
                {
                    "hand": hid,
                    "mean_speed": stats.get("mean_speed", 0.0),
                    "max_speed": stats.get("max_speed", 0.0),
                    "mean_acceleration": stats.get("mean_acceleration", 0.0),
                    "motion_ratio": stats.get("motion_ratio", 0.0),
                },
            )

        # Stream IMU charts live (pick the first available hand or right hand preferred)
        primary_hid = "right" if "right" in pseudo_imu_output["hands"] else "left"
        if primary_hid in pseudo_imu_output["hands"]:
            hand_imu = pseudo_imu_output["hands"][primary_hid]
            hand_stats = motion_stats_output["hands"][primary_hid]
            for f in range(total_frames):
                if f % 2 != 0: continue # Stream every 2nd frame to keep up with UI
                
                v_x = hand_stats["velocity"][f]["x"] if hand_stats["velocity"][f] else 0.0
                v_y = hand_stats["velocity"][f]["y"] if hand_stats["velocity"][f] else 0.0
                
                a_x = hand_imu["pseudo_accel_x"][f] if hand_imu["pseudo_accel_x"][f] else 0.0
                a_y = hand_imu["pseudo_accel_y"][f] if hand_imu["pseudo_accel_y"][f] else 0.0
                a_mag = hand_imu["pseudo_accel_magnitude"][f] if hand_imu["pseudo_accel_magnitude"][f] else 0.0
                
                jerk = hand_imu["pseudo_jerk"][f] if hand_imu["pseudo_jerk"][f] else 0.0
                energy = (v_x**2 + v_y**2) * 0.5 # proxy for kinetic energy

                emit_live_metric(
                    "Motion Analyzer",
                    "imu",
                    {
                        "acc_x": a_x,
                        "acc_y": a_y,
                        "acc_mag": a_mag,
                        "vel_x": v_x,
                        "vel_y": v_y,
                        "jerk": jerk,
                        "energy": energy
                    },
                    frame_id=f,
                )
                time.sleep(0.005)

        print(f"  Motion analysis complete.")
        print(f"  Saved statistics to {out_stats}")
        print(f"  Saved pseudo-IMU to {out_imu}")
        return out_stats, out_imu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Motion Analyzer")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    args = parser.parse_args()
    
    session_dir = args.session
    trajectories_path = os.path.join(session_dir, "trajectories.json")
    hand_kp_path = os.path.join(session_dir, "hand_keypoints_2d.json")
    metadata_path = os.path.join(session_dir, "metadata.json")
    
    if not os.path.isfile(trajectories_path):
        print(f"Error: trajectories.json not found in {session_dir}")
        sys.exit(1)
    if not os.path.isfile(metadata_path):
        print(f"Error: metadata.json not found in {session_dir}")
        sys.exit(1)
        
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        
    config = Config(output_dir=session_dir)
    
    print("=" * 60)
    print("  Motion Analyzer — Standalone Test")
    print("=" * 60)
    
    analyzer = MotionAnalyzer(config)
    analyzer.analyze(trajectories_path, metadata, hand_kp_path)
