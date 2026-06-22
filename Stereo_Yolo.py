#!/usr/bin/env python3
"""
Adaptive Headlight: Stereo Depth (CREStereo) + Face Detection (YOLOv8n-face)
"""

import numpy as np
import cv2
import yaml
import time
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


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
        
        # Check output shape to determine format
        self.output_shape = self.outputs[0]['shape']
        print(f"[YOLO-Face] Ready - Input: {self.input_h}x{self.input_w}, Output: {self.output_shape}")
    
    def detect(self, img: np.ndarray):
        """Returns list of (x1, y1, x2, y2, confidence) for faces"""
        orig_h, orig_w = img.shape[:2]
        
        # Preprocess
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
        
        # Parse output
        output = self.outputs[0]['host'].reshape(self.output_shape)
        
        # YOLOv8-face output format: (1, 20, 8400) or (1, 5, 8400)
        # Channels: x, y, w, h, conf, [landmarks...]
        if len(output.shape) == 3:
            preds = output[0].T  # (8400, num_channels)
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
                
                # Clamp to image bounds
                x1 = max(0, min(x1, orig_w - 1))
                y1 = max(0, min(y1, orig_h - 1))
                x2 = max(0, min(x2, orig_w - 1))
                y2 = max(0, min(y2, orig_h - 1))
                
                # Skip tiny or invalid boxes
                if x2 - x1 > 10 and y2 - y1 > 10:
                    detections.append((x1, y1, x2, y2, float(conf)))
        
        # NMS
        if detections:
            boxes = np.array([[d[0], d[1], d[2], d[3]] for d in detections])
            scores = np.array([d[4] for d in detections])
            indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf_thresh, 0.5)
            if len(indices) > 0:
                return [detections[i] for i in indices.flatten()]
        return []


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
    
    print(f"[Calib] {image_size}, fx={fx:.1f}, baseline={baseline*1000:.1f}mm")
    
    # Load models
    stereo = TRTStereo('models/crestereo_360x640.engine')
    yolo = TRTYOLOFace('models/yolov12l-face.engine', conf_thresh=0.4)
    
    # Headlight offset (camera to headlight, adjust for your setup)
    # dx = headlight is X meters to the RIGHT of camera
    # dy = headlight is Y meters BELOW camera (negative = above)
    # dz = headlight is Z meters IN FRONT of camera
    hl_dx, hl_dy, hl_dz = 0.2, -0.3, 0.0
    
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
    
    print("=" * 50)
    print("Adaptive Headlight System - CREStereo + YOLOv8-Face")
    print("=" * 50)
    print("Running... Press 'q' to quit")
    print("")
    
    frame_count = 0
    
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
        
        # Process detections
        vis = left_rect.copy()
        led_state = [[True, True], [True, True]]  # All ON initially
        
        for (x1, y1, x2, y2, conf) in faces:
            # Face center (bbox IS the face)
            face_u = (x1 + x2) // 2
            face_v = (y1 + y2) // 2
            
            # Sample depth at face center
            dh, dw = depth_map.shape
            face_u_clamped = max(0, min(face_u, dw - 1))
            face_v_clamped = max(0, min(face_v, dh - 1))
            
            # Use region around face center for robust depth
            region = 5
            v_start = max(0, face_v_clamped - region)
            v_end = min(dh, face_v_clamped + region)
            u_start = max(0, face_u_clamped - region)
            u_end = min(dw, face_u_clamped + region)
            
            depth_region = depth_map[v_start:v_end, u_start:u_end]
            valid = depth_region[(depth_region > 0.5) & (depth_region < 20)]
            
            if len(valid) == 0:
                # Draw box but skip LED processing
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(vis, "No depth", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                continue
            
            depth = np.median(valid)
            
            # 3D lift (camera frame)
            x_cam = (face_u - cx) * depth / fx
            y_cam = (face_v - cy) * depth / fy
            z_cam = depth
            
            # Parallax correction (camera -> headlight frame)
            x_hl = x_cam - hl_dx
            y_hl = y_cam - hl_dy
            z_hl = z_cam - hl_dz
            
            # LED zone angles
            theta_h = np.arctan2(x_hl, z_hl)  # Horizontal angle
            theta_v = np.arctan2(y_hl, z_hl)  # Vertical angle
            
            # Map to 2x2 LED grid
            led_col = 0 if theta_h < 0 else 1  # Left / Right
            led_row = 0 if theta_v < 0 else 1  # Top / Bottom
            
            # Turn OFF LED zone if face in range (3-15m)
            if 3.0 < depth < 15.0:
                led_state[led_row][led_col] = False
            
            # Draw detection
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(vis, (face_u, face_v), 5, (0, 0, 255), -1)
            
            # Info text
            info = f"{depth:.1f}m [{led_row}][{led_col}]"
            cv2.putText(vis, info, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Angle info (smaller)
            angle_info = f"H:{np.degrees(theta_h):.1f} V:{np.degrees(theta_v):.1f}"
            cv2.putText(vis, angle_info, (x1, y2 + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        t4 = time.time()
        
        # Draw LED state grid (top-right corner)
        led_labels = [["TL", "TR"], ["BL", "BR"]]
        for row in range(2):
            for col in range(2):
                color = (0, 255, 0) if led_state[row][col] else (0, 0, 255)
                x = vis.shape[1] - 90 + col * 40
                y = 10 + row * 40
                cv2.rectangle(vis, (x, y), (x + 35, y + 35), color, -1)
                cv2.rectangle(vis, (x, y), (x + 35, y + 35), (255, 255, 255), 1)
                # Label
                cv2.putText(vis, led_labels[row][col], (x + 5, y + 23),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        # FPS display
        fps = 1.0 / (t4 - t0) if (t4 - t0) > 0 else 0
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Face count
        cv2.putText(vis, f"Faces: {len(faces)}", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Show
        cv2.imshow('Adaptive Headlight - CREStereo + Face', vis)
        
        # Depth visualization (optional)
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
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == '__main__':
    main()