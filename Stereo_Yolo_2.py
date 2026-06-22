#!/usr/bin/env python3
"""
Adaptive Headlight: CREStereo + YOLOv12l-face
- 100mm baseline
- Temporal depth filtering (5 frames)
- LED hysteresis (3/5 frames to toggle)
"""

import numpy as np
import cv2
import yaml
import time
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from collections import deque


class TRTStereo:
    """CREStereo depth estimation"""
    
    def __init__(self, engine_path: str):
        print(f"[Stereo] Loading: {engine_path}")
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.inputs, self.outputs = [], []
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            
            binding = {'name': name, 'host': host, 'device': device, 'shape': shape}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(binding)
            else:
                self.outputs.append(binding)
        
        print(f"[Stereo] Ready - Input: {self.inputs[0]['shape']}")
    
    def infer(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left_p = self._preprocess(left)
        right_p = self._preprocess(right)
        
        np.copyto(self.inputs[0]['host'], left_p.ravel())
        np.copyto(self.inputs[1]['host'], right_p.ravel())
        
        for inp in self.inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], self.stream)
            self.context.set_tensor_address(inp['name'], int(inp['device']))
        for out in self.outputs:
            self.context.set_tensor_address(out['name'], int(out['device']))
        
        self.context.execute_async_v3(self.stream.handle)
        
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
        self.stream.synchronize()
        
        return self.outputs[0]['host'].reshape(self.outputs[0]['shape'])[0, 0].copy()
    
    def _preprocess(self, img):
        _, _, h, w = self.inputs[0]['shape']
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(img.transpose(2, 0, 1)[np.newaxis])


class TRTYOLOFace:
    """YOLOv12l-face detector"""
    
    def __init__(self, engine_path: str, conf_thresh: float = 0.5):
        print(f"[YOLO-Face] Loading: {engine_path}")
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.conf_thresh = conf_thresh
        self.inputs, self.outputs = [], []
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            
            binding = {'name': name, 'host': host, 'device': device, 'shape': shape}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(binding)
            else:
                self.outputs.append(binding)
        
        _, _, self.input_h, self.input_w = self.inputs[0]['shape']
        self.output_shape = self.outputs[0]['shape']
        print(f"[YOLO-Face] Ready - Input: {self.input_h}x{self.input_w}, Output: {self.output_shape}")
    
    def detect(self, img: np.ndarray):
        orig_h, orig_w = img.shape[:2]
        
        img_r = cv2.resize(img, (self.input_w, self.input_h))
        img_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_r = np.ascontiguousarray(img_r.transpose(2, 0, 1)[np.newaxis])
        
        np.copyto(self.inputs[0]['host'], img_r.ravel())
        
        for inp in self.inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], self.stream)
            self.context.set_tensor_address(inp['name'], int(inp['device']))
        for out in self.outputs:
            self.context.set_tensor_address(out['name'], int(out['device']))
        
        self.context.execute_async_v3(self.stream.handle)
        
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
        self.stream.synchronize()
        
        output = self.outputs[0]['host'].reshape(self.output_shape)
        
        if len(output.shape) == 3:
            preds = output[0].T
        else:
            preds = output.T
        
        detections = []
        scale_x = orig_w / self.input_w
        scale_y = orig_h / self.input_h
        
        for pred in preds:
            x, y, w, h = pred[:4]
            conf = pred[4] if len(pred) > 4 else 1.0
            
            if conf > self.conf_thresh:
                x1 = int((x - w/2) * scale_x)
                y1 = int((y - h/2) * scale_y)
                x2 = int((x + w/2) * scale_x)
                y2 = int((y + h/2) * scale_y)
                
                x1 = max(0, min(x1, orig_w - 1))
                y1 = max(0, min(y1, orig_h - 1))
                x2 = max(0, min(x2, orig_w - 1))
                y2 = max(0, min(y2, orig_h - 1))
                
                if x2 - x1 > 10 and y2 - y1 > 10:
                    detections.append((x1, y1, x2, y2, float(conf)))
        
        if detections:
            boxes = np.array([[d[0], d[1], d[2], d[3]] for d in detections])
            scores = np.array([d[4] for d in detections])
            indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf_thresh, 0.5)
            if len(indices) > 0:
                return [detections[i] for i in indices.flatten()]
        return []


class FaceTracker:
    """Simple face tracker for temporal filtering"""
    
    def __init__(self, max_distance=50, history_len=5):
        self.tracks = {}  # track_id -> {'center': (u,v), 'depths': deque, 'zone': (row,col), 'zone_history': deque}
        self.next_id = 0
        self.max_distance = max_distance
        self.history_len = history_len
    
    def update(self, faces, depths, zones):
        """
        Match faces to existing tracks, return stable depths and zones
        faces: list of (x1,y1,x2,y2,conf)
        depths: list of raw depths
        zones: list of (row, col)
        
        Returns: list of (face, stable_depth, stable_zone, track_id)
        """
        results = []
        used_tracks = set()
        
        for face, depth, zone in zip(faces, depths, zones):
            x1, y1, x2, y2, conf = face
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            # Find closest existing track
            best_track = None
            best_dist = self.max_distance
            
            for tid, track in self.tracks.items():
                if tid in used_tracks:
                    continue
                dist = np.sqrt((center[0] - track['center'][0])**2 + 
                               (center[1] - track['center'][1])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_track = tid
            
            if best_track is not None:
                # Update existing track
                track = self.tracks[best_track]
                track['center'] = center
                if depth > 0:
                    track['depths'].append(depth)
                track['zone_history'].append(zone)
                used_tracks.add(best_track)
                tid = best_track
            else:
                # Create new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'center': center,
                    'depths': deque([depth] if depth > 0 else [], maxlen=self.history_len),
                    'zone': zone,
                    'zone_history': deque([zone], maxlen=self.history_len)
                }
                used_tracks.add(tid)
            
            track = self.tracks[tid]
            
            # Compute stable depth (median of history)
            if len(track['depths']) > 0:
                stable_depth = float(np.median(track['depths']))
            else:
                stable_depth = depth
            
            # Compute stable zone (mode of history)
            if len(track['zone_history']) > 0:
                zone_counts = {}
                for z in track['zone_history']:
                    zone_counts[z] = zone_counts.get(z, 0) + 1
                stable_zone = max(zone_counts, key=zone_counts.get)
            else:
                stable_zone = zone
            
            results.append((face, stable_depth, stable_zone, tid))
        
        # Remove stale tracks
        stale = [tid for tid in self.tracks if tid not in used_tracks]
        for tid in stale:
            del self.tracks[tid]
        
        return results


class LEDController:
    """LED state with hysteresis"""
    
    def __init__(self, rows=2, cols=2, on_thresh=2, off_thresh=3, history_len=5):
        self.rows = rows
        self.cols = cols
        self.state = [[True] * cols for _ in range(rows)]
        self.history = [[deque(maxlen=history_len) for _ in range(cols)] for _ in range(rows)]
        self.on_thresh = on_thresh   # Need this many "no face" frames to turn ON
        self.off_thresh = off_thresh  # Need this many "face" frames to turn OFF
    
    def update(self, active_zones):
        """
        active_zones: list of (row, col) where faces are detected
        Returns: current LED state
        """
        # Record which zones have faces this frame
        has_face = [[False] * self.cols for _ in range(self.rows)]
        for (row, col) in active_zones:
            if 0 <= row < self.rows and 0 <= col < self.cols:
                has_face[row][col] = True
        
        # Update history and state
        for r in range(self.rows):
            for c in range(self.cols):
                self.history[r][c].append(has_face[r][c])
                
                face_count = sum(self.history[r][c])
                no_face_count = len(self.history[r][c]) - face_count
                
                if self.state[r][c]:  # LED is ON
                    if face_count >= self.off_thresh:
                        self.state[r][c] = False  # Turn OFF
                else:  # LED is OFF
                    if no_face_count >= self.on_thresh:
                        self.state[r][c] = True  # Turn ON
        
        return self.state


def main():
    # Load calibration
    with open('left.yaml', 'r') as f:
        left_p = yaml.safe_load(f)
    with open('right.yaml', 'r') as f:
        right_p = yaml.safe_load(f)
    
    image_size = (left_p['image_width'], left_p['image_height'])
    K_left = np.array(left_p['camera_matrix']['data']).reshape(3, 3)
    D_left = np.array(left_p['distortion_coefficients']['data'])
    R_left = np.array(left_p['rectification_matrix']['data']).reshape(3, 3)
    P_left = np.array(left_p['projection_matrix']['data']).reshape(3, 4)
    K_right = np.array(right_p['camera_matrix']['data']).reshape(3, 3)
    D_right = np.array(right_p['distortion_coefficients']['data'])
    R_right = np.array(right_p['rectification_matrix']['data']).reshape(3, 3)
    P_right = np.array(right_p['projection_matrix']['data']).reshape(3, 4)
    
    fx, fy = P_left[0, 0], P_left[1, 1]
    cx, cy = P_left[0, 2], P_left[1, 2]
    baseline = -P_right[0, 3] / P_right[0, 0]
    
    map_lx, map_ly = cv2.initUndistortRectifyMap(K_left, D_left, R_left, P_left, image_size, cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(K_right, D_right, R_right, P_right, image_size, cv2.CV_32FC1)
    
    print(f"[Calib] {image_size}, fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"[Calib] baseline={baseline*1000:.1f}mm")
    
    # Load models
    stereo = TRTStereo('models/crestereo_360x640.engine')
    yolo = TRTYOLOFace('models/yolov12l-face.engine', conf_thresh=0.4)
    
    # Initialize tracker and LED controller
    tracker = FaceTracker(max_distance=50, history_len=5)
    led_ctrl = LEDController(rows=2, cols=2, on_thresh=2, off_thresh=3, history_len=5)
    
    # Headlight offset (camera to headlight)
    # ADJUST THESE FOR YOUR PHYSICAL SETUP
    hl_dx = 0.0   # headlight X offset from camera (+ = right)
    hl_dy = 0.0   # headlight Y offset from camera (+ = down)
    hl_dz = 0.0   # headlight Z offset from camera (+ = forward)
    
    # Depth range for LED control
    MIN_DEPTH = 3.0
    MAX_DEPTH = 10.0
    
    # Camera
    pipeline = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        "video/x-raw,format=BGR ! appsink drop=1"
    )
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print("Camera failed!")
        return
    
    print("=" * 60)
    print("Adaptive Headlight System v3")
    print("  - 100mm baseline")
    print("  - Temporal depth filtering (5 frames)")
    print("  - LED hysteresis (3/5 frames)")
    print("=" * 60)
    print(f"Depth range: {MIN_DEPTH}m - {MAX_DEPTH}m")
    print("Press 'q' to quit, 'd' for debug info")
    print("")
    
    frame_count = 0
    debug_mode = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        t0 = time.time()
        
        # Split & rectify
        h, w = frame.shape[:2]
        left = frame[0:h//2, 0:w//2]
        right = frame[0:h//2, w//2:w]
        left_rect = cv2.remap(left, map_lx, map_ly, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right, map_rx, map_ry, cv2.INTER_LINEAR)
        t1 = time.time()
        
        # Stereo depth
        disparity = stereo.infer(left_rect, right_rect)
        with np.errstate(divide='ignore', invalid='ignore'):
            depth_map = (baseline * fx) / disparity
            depth_map[disparity <= 0] = 0
            depth_map[np.isinf(depth_map)] = 0
        t2 = time.time()
        
        # Face detection
        faces = yolo.detect(left_rect)
        t3 = time.time()
        
        # Process faces - get raw depths and zones
        raw_depths = []
        raw_zones = []
        
        for (x1, y1, x2, y2, conf) in faces:
            face_u = (x1 + x2) // 2
            face_v = (y1 + y2) // 2
            
            # Sample depth
            dh, dw = depth_map.shape
            region = 10
            v_start = max(0, face_v - region)
            v_end = min(dh, face_v + region)
            u_start = max(0, face_u - region)
            u_end = min(dw, face_u + region)
            
            depth_region = depth_map[v_start:v_end, u_start:u_end]
            valid = depth_region[(depth_region > 0.5) & (depth_region < 20)]
            
            if len(valid) > 0:
                depth = float(np.median(valid))
            else:
                depth = -1
            
            raw_depths.append(depth)
            
            # Compute zone via 3D lift
            if depth > 0:
                x_cam = (face_u - cx) * depth / fx
                y_cam = (face_v - cy) * depth / fy
                z_cam = depth
                
                # Parallax correction
                x_hl = x_cam - hl_dx
                y_hl = y_cam - hl_dy
                z_hl = z_cam - hl_dz
                
                theta_h = np.arctan2(x_hl, z_hl)
                theta_v = np.arctan2(y_hl, z_hl)
                
                col = 0 if theta_h < 0 else 1
                row = 0 if theta_v < 0 else 1
                raw_zones.append((row, col))
            else:
                raw_zones.append((-1, -1))
        
        # Temporal filtering via tracker
        tracked = tracker.update(faces, raw_depths, raw_zones)
        
        # Collect active zones (faces in depth range)
        active_zones = []
        for (face, stable_depth, stable_zone, tid) in tracked:
            if stable_depth > 0 and MIN_DEPTH < stable_depth < MAX_DEPTH:
                if stable_zone[0] >= 0:
                    active_zones.append(stable_zone)
        
        # Update LED state with hysteresis
        led_state = led_ctrl.update(active_zones)
        t4 = time.time()
        
        # Visualization
        vis = left_rect.copy()
        
        for (face, stable_depth, stable_zone, tid) in tracked:
            x1, y1, x2, y2, conf = face
            face_u = (x1 + x2) // 2
            face_v = (y1 + y2) // 2
            
            in_range = stable_depth > 0 and MIN_DEPTH < stable_depth < MAX_DEPTH
            
            if stable_depth > 0:
                color = (0, 255, 0) if in_range else (128, 128, 128)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.circle(vis, (face_u, face_v), 5, (0, 0, 255), -1)
                
                info = f"T{tid}: {stable_depth:.1f}m [{stable_zone[0]}][{stable_zone[1]}]"
                cv2.putText(vis, info, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                if debug_mode:
                    # Show raw vs stable
                    raw_idx = [i for i, (f, _, _, _) in enumerate(tracked) if f == face]
                    if raw_idx:
                        raw_d = raw_depths[raw_idx[0]] if raw_idx[0] < len(raw_depths) else -1
                        debug_info = f"raw:{raw_d:.2f}"
                        cv2.putText(vis, debug_info, (x1, y2 + 15),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            else:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(vis, "No depth", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        
        # Draw LED state grid
        led_labels = [["TL", "TR"], ["BL", "BR"]]
        for row in range(2):
            for col in range(2):
                color = (0, 255, 0) if led_state[row][col] else (0, 0, 255)
                x = vis.shape[1] - 90 + col * 40
                y = 10 + row * 40
                cv2.rectangle(vis, (x, y), (x + 35, y + 35), color, -1)
                cv2.rectangle(vis, (x, y), (x + 35, y + 35), (255, 255, 255), 1)
                cv2.putText(vis, led_labels[row][col], (x + 5, y + 23),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        # FPS display
        fps = 1.0 / (t4 - t0) if (t4 - t0) > 0 else 0
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"Faces: {len(faces)} | Tracked: {len(tracked)}", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        if debug_mode:
            cv2.putText(vis, "DEBUG ON", (10, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        cv2.imshow('Adaptive Headlight v3', vis)
        
        # Depth visualization
        depth_vis = np.clip(depth_map, 0, 15)
        depth_vis = (depth_vis / 15 * 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        cv2.imshow('Depth Map', depth_color)
        
        # Print timing every 30 frames
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Rect: {(t1-t0)*1000:.0f}ms | "
                  f"Stereo: {(t2-t1)*1000:.0f}ms | "
                  f"YOLO: {(t3-t2)*1000:.0f}ms | "
                  f"Total: {(t4-t0)*1000:.0f}ms = {fps:.1f} FPS | "
                  f"Faces: {len(faces)}")
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == '__main__':
    main()