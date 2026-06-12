import argparse
import glob
import json
import os
import sys
import gc
import time

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.live_stream import emit_live_frame, emit_live_metric

class DepthEstimator:
    def __init__(self, config: Config):
        self.config = config
        self.model_name = getattr(
            self.config,
            "depth_model_name",
            "depth-anything/Depth-Anything-V2-Small-hf",
        )

        self.model_path = self._resolve_local_model_path(self.model_name)

        start_load = time.perf_counter()
        load_source = self.model_path if self.model_path else self.model_name
        print(f"  Loading {load_source} (local cache only)...")
        device = getattr(self.config, "device", "cpu")
        pipeline_device = -1 if str(device).lower() == "cpu" else device

        processor_source = self.model_path or self.model_name
        processor = AutoImageProcessor.from_pretrained(processor_source, local_files_only=True)
        model = AutoModelForDepthEstimation.from_pretrained(processor_source, local_files_only=True)
        self.pipe = pipeline(
            task="depth-estimation", 
            model=model,
            image_processor=processor,
            device=pipeline_device,
        )
        self.load_time = time.perf_counter() - start_load
        
        self.batch_size = max(1, int(getattr(self.config, 'depth_batch_size', 4)))

    @staticmethod
    def _resolve_local_model_path(model_name: str) -> str | None:
        """Return a local Hugging Face snapshot path when the cache exists."""
        cache_root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        repo_dir = "models--" + model_name.replace("/", "--")
        refs_main = os.path.join(cache_root, repo_dir, "refs", "main")
        if not os.path.exists(refs_main):
            return None

        try:
            with open(refs_main, "r", encoding="utf-8") as f:
                snapshot_hash = f.read().strip()
        except OSError:
            return None

        snapshot_dir = os.path.join(cache_root, repo_dir, "snapshots", snapshot_hash)
        return snapshot_dir if os.path.isdir(snapshot_dir) else None
        
    def estimate(self, frames_dir: str, output_dir: str, metadata: dict):
        fps = metadata.get("fps", 30.0)
        frame_w = metadata.get("width", 1920)
        frame_h = metadata.get("height", 1080)
        
        execution_mode = getattr(self.config, 'execution_mode', "FAST_ANALYSIS")
        save_disk = (execution_mode == "EXPORT_DATASET")
        
        depth_frames_dir = os.path.join(output_dir, "depth_frames")
        depth_video_path = os.path.join(output_dir, "depth.mp4")
        
        if save_disk:
            os.makedirs(depth_frames_dir, exist_ok=True)
            
        frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))
        total_frames = len(frame_paths)
        
        if total_frames == 0:
            raise FileNotFoundError(f"No frames found in {frames_dir}")
            
        do_skip = getattr(self.config, 'skip_frames', True) # Defaulting to True for depth
        skip_step = getattr(self.config, 'depth_skip_frames', 5) if do_skip else 1
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 12)))
        
        keyframe_indices = list(range(0, total_frames, skip_step))
        if keyframe_indices[-1] != total_frames - 1:
            keyframe_indices.append(total_frames - 1)
            
        total_keyframes = len(keyframe_indices)
        inference_size = getattr(self.config, 'depth_inference_size', 384)
        
        print(f"  Estimating depth for {total_frames} frames (processing {total_keyframes} keyframes, skip={skip_step})...")
        print(f"  Execution Mode: {execution_mode} (Disk I/O: {'Enabled' if save_disk else 'Disabled'})")
        
        # Timing dictionaries
        timers = {
            "Frame Loading & Preprocessing": 0.0,
            "Depth Inference": 0.0,
            "Resizing & Colormap": 0.0,
            "Interpolation": 0.0,
            "Disk I/O": 0.0,
            "Memory Management": 0.0,
            "Metadata Generation": 0.0
        }
        
        start_time = time.time()
        
        video_writer = None
        if save_disk:
            t_io = time.perf_counter()
            video_writer = cv2.VideoWriter(
                depth_video_path, 
                cv2.VideoWriter_fourcc(*'mp4v'), 
                fps, 
                (frame_w, frame_h)
            )
            timers["Disk I/O"] += (time.perf_counter() - t_io)
        
        relative_distances = []
        
        # Store in-memory
        in_memory_depth_maps = [None] * total_frames
        
        prev_key_idx = None
        prev_key_depth = None
        
        def _process_and_store(f_id, d_norm):
            t_start = time.perf_counter()
            
            mean_val = float(np.mean(d_norm))
            min_val = float(np.min(d_norm))
            max_val = float(np.max(d_norm))
            std_val = float(np.std(d_norm))
            
            relative_distances.append({
                "frame_id": f_id,
                "mean_depth": round(mean_val, 4),
                "min_depth": round(min_val, 4),
                "max_depth": round(max_val, 4),
                "std_depth": round(std_val, 4)
            })
            
            # Store raw float depth map in memory (small ~589 KB per frame)
            # Size is inference_size x inference_size
            in_memory_depth_maps[f_id] = d_norm.copy()
            timers["Memory Management"] += (time.perf_counter() - t_start)
            
            if save_disk:
                t_cm = time.perf_counter()
                d_uint8 = ((1.0 - d_norm) * 255).clip(0, 255).astype(np.uint8)
                colored = cv2.applyColorMap(d_uint8, cv2.COLORMAP_INFERNO)
                if colored.shape[1] != frame_w or colored.shape[0] != frame_h:
                    colored = cv2.resize(colored, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
                timers["Resizing & Colormap"] += (time.perf_counter() - t_cm)
                
                t_io = time.perf_counter()
                cv2.imwrite(os.path.join(depth_frames_dir, f"depth_{f_id:05d}.jpg"), colored)
                video_writer.write(colored)
                timers["Disk I/O"] += (time.perf_counter() - t_io)

                if f_id % preview_stride == 0 or f_id == total_frames - 1:
                    emit_live_frame(
                        "Depth Estimator",
                        colored,
                        caption=f"Depth estimation frame {f_id + 1}/{total_frames}",
                        frame_id=f_id,
                        progress=(f_id + 1) / max(1, total_frames),
                    )
                    emit_live_metric(
                        "Depth Estimator",
                        "depth",
                        {
                            "mean_depth": round(mean_val, 4),
                            "min_depth": round(min_val, 4),
                            "max_depth": round(max_val, 4),
                            "std_depth": round(std_val, 4),
                        },
                        frame_id=f_id,
                    )
            elif f_id % preview_stride == 0 or f_id == total_frames - 1:
                d_uint8 = ((1.0 - d_norm) * 255).clip(0, 255).astype(np.uint8)
                colored = cv2.applyColorMap(d_uint8, cv2.COLORMAP_INFERNO)
                if colored.shape[1] != frame_w or colored.shape[0] != frame_h:
                    colored = cv2.resize(colored, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
                emit_live_frame(
                    "Depth Estimator",
                    colored,
                    caption=f"Depth estimation frame {f_id + 1}/{total_frames}",
                    frame_id=f_id,
                    progress=(f_id + 1) / max(1, total_frames),
                )
                emit_live_metric(
                    "Depth Estimator",
                    "depth",
                    {
                        "mean_depth": round(mean_val, 4),
                        "min_depth": round(min_val, 4),
                        "max_depth": round(max_val, 4),
                        "std_depth": round(std_val, 4),
                    },
                    frame_id=f_id,
                )
            
        for i in tqdm(range(0, len(keyframe_indices), self.batch_size), desc="  Depth batches", dynamic_ncols=True):
            batch_idx = keyframe_indices[i:i+self.batch_size]
            
            # 1. Loading & Preprocessing
            t0 = time.perf_counter()
            batch_imgs = []
            for idx in batch_idx:
                with Image.open(frame_paths[idx]) as img:
                    img_rgb = img.convert("RGB")
                    img_resized = img_rgb.resize((inference_size, inference_size), Image.Resampling.BILINEAR)
                    batch_imgs.append(img_resized)
            timers["Frame Loading & Preprocessing"] += (time.perf_counter() - t0)
            
            # 2. Inference
            t0 = time.perf_counter()
            outputs = self.pipe(batch_imgs)
            timers["Depth Inference"] += (time.perf_counter() - t0)
            
            if not isinstance(outputs, list):
                outputs = [outputs]
                
            for idx, out in zip(batch_idx, outputs):
                # 3. Postprocess
                t0 = time.perf_counter()
                curr_depth = np.array(out["depth"]).astype(np.float32) / 255.0
                timers["Memory Management"] += (time.perf_counter() - t0)
                
                # 4. Interpolation
                t0 = time.perf_counter()
                if prev_key_idx is not None:
                    num_interp = idx - prev_key_idx
                    for step in range(1, num_interp + 1):
                        alpha = step / num_interp
                        interp_depth = prev_key_depth * (1.0 - alpha) + curr_depth * alpha
                        curr_id = prev_key_idx + step
                        timers["Interpolation"] += (time.perf_counter() - t0)
                        
                        _process_and_store(curr_id, interp_depth)
                        
                        t0 = time.perf_counter()
                else:
                    timers["Interpolation"] += (time.perf_counter() - t0)
                    _process_and_store(idx, curr_depth)
                    t0 = time.perf_counter()
                    
                prev_key_idx = idx
                prev_key_depth = curr_depth.copy()
                
            t0 = time.perf_counter()
            del outputs
            del batch_imgs
            gc.collect()
            timers["Memory Management"] += (time.perf_counter() - t0)
            
        t0 = time.perf_counter()
        if save_disk and video_writer:
            video_writer.release()
        timers["Disk I/O"] += (time.perf_counter() - t0)
        
        t0 = time.perf_counter()
        metadata_out = {
            "model": "Depth-Anything-V2-Small",
            "colormap": "INFERNO",
            "frames_processed": total_frames,
            "notes": "Relative depth only. Larger values = farther from camera.",
            "relative_distances": relative_distances
        }
        
        meta_path = os.path.join(output_dir, "depth_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata_out, f, indent=2)
        timers["Metadata Generation"] += (time.perf_counter() - t0)
            
        total_time = time.time() - start_time
        
        print(f"\n" + "="*50)
        print("  DEPTH ESTIMATION PROFILING REPORT")
        print("="*50)
        print(f"  Total Runtime   : {total_time:.2f} s")
        print(f"  Effective FPS   : {(total_frames/total_time):.2f} FPS")
        print(f"  Model Loading   : {self.load_time:.2f} s")
        for k, v in timers.items():
            print(f"  {k:<20}: {v:.2f} s")
        print("="*50 + "\n")
        
        return depth_frames_dir, depth_video_path, meta_path, in_memory_depth_maps

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Depth Estimator")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    parser.add_argument("--skip_frames", action="store_true", help="Enable interpolation for long videos (>500 frames)")
    args = parser.parse_args()
    
    session_dir = args.session
    frames_dir = os.path.join(session_dir, "rgb_frames")
    metadata_path = os.path.join(session_dir, "metadata.json")
    
    if not os.path.exists(metadata_path):
        print(f"Error: metadata.json not found in {session_dir}")
        sys.exit(1)
        
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        
    config = Config(output_dir=session_dir)
    config.skip_frames = args.skip_frames
    
    print("=" * 60)
    print("  Depth Estimator — Standalone Test")
    print("=" * 60)
    
    estimator = DepthEstimator(config)
    estimator.estimate(frames_dir, session_dir, metadata)
