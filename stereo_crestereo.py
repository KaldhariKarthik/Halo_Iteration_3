#!/usr/bin/env python3
"""
CREStereo Stereo Pipeline using TensorRT
Dense disparity estimation using deep learning

Usage: python3 stereo_crestereo.py
"""

import cv2
import numpy as np
import yaml
import time
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # Initializes CUDA


class TRTInference:
    """TensorRT inference wrapper for CREStereo"""
    
    def __init__(self, engine_path: str):
        self.logger = trt.Logger(trt.Logger.WARNING)
        
        # Load engine
        print(f"[TRT] Loading engine: {engine_path}")
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # Get input/output info
        self.input_names = []
        self.output_names = []
        self.bindings = []
        self.inputs = []
        self.outputs = []
        self.stream = cuda.Stream()
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = self.engine.get_tensor_shape(name)
            size = trt.volume(shape)
            
            # Allocate host and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.bindings.append(int(device_mem))
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
                self.inputs.append({'host': host_mem, 'device': device_mem, 'shape': shape, 'dtype': dtype})
                print(f"[TRT] Input '{name}': {shape} ({dtype})")
            else:
                self.output_names.append(name)
                self.outputs.append({'host': host_mem, 'device': device_mem, 'shape': shape, 'dtype': dtype})
                print(f"[TRT] Output '{name}': {shape} ({dtype})")
    
    def infer(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """
        Run inference on stereo pair
        
        Args:
            left_img: Left image (H, W, 3) BGR uint8
            right_img: Right image (H, W, 3) BGR uint8
        
        Returns:
            disparity: Disparity map (H, W) float32
        """
        # Preprocess images
        left = self._preprocess(left_img)
        right = self._preprocess(right_img)
        
        # Copy inputs to host memory
        np.copyto(self.inputs[0]['host'], left.ravel())
        np.copyto(self.inputs[1]['host'], right.ravel())
        
        # Transfer to device
        for inp in self.inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], self.stream)
        
        # Set tensor addresses
        for i, name in enumerate(self.input_names):
            self.context.set_tensor_address(name, self.inputs[i]['device'])
        for i, name in enumerate(self.output_names):
            self.context.set_tensor_address(name, self.outputs[i]['device'])
        
        # Run inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Transfer output back
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
        
        self.stream.synchronize()
        
        # Get output - shape is (1, 2, H, W), we want first channel
        output = self.outputs[0]['host'].reshape(self.outputs[0]['shape'])
        disparity = output[0, 0]  # First batch, first channel (disparity)
        
        return disparity.copy()
    
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Preprocess image for CREStereo"""
        # Expected input shape from engine
        _, c, h, w = self.inputs[0]['shape']
        
        # Resize if needed
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        
        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and convert to float32
        img = img.astype(np.float32) / 255.0
        
        # HWC to CHW
        img = img.transpose(2, 0, 1)
        
        # Add batch dimension
        img = np.expand_dims(img, 0)
        
        return np.ascontiguousarray(img)


class StereoCalibration:
    """Stereo calibration and rectification"""
    
    def __init__(self, left_yaml: str, right_yaml: str):
        with open(left_yaml, 'r') as f:
            left_params = yaml.safe_load(f)
        with open(right_yaml, 'r') as f:
            right_params = yaml.safe_load(f)
        
        self.image_size = (left_params['image_width'], left_params['image_height'])
        
        self.K_left = np.array(left_params['camera_matrix']['data']).reshape(3, 3)
        self.D_left = np.array(left_params['distortion_coefficients']['data'])
        self.R_left = np.array(left_params['rectification_matrix']['data']).reshape(3, 3)
        self.P_left = np.array(left_params['projection_matrix']['data']).reshape(3, 4)
        
        self.K_right = np.array(right_params['camera_matrix']['data']).reshape(3, 3)
        self.D_right = np.array(right_params['distortion_coefficients']['data'])
        self.R_right = np.array(right_params['rectification_matrix']['data']).reshape(3, 3)
        self.P_right = np.array(right_params['projection_matrix']['data']).reshape(3, 4)
        
        self.fx = self.P_left[0, 0]
        self.fy = self.P_left[1, 1]
        self.cx = self.P_left[0, 2]
        self.cy = self.P_left[1, 2]
        self.baseline = -self.P_right[0, 3] / self.P_right[0, 0]
        
        # Create rectification maps
        self.map_left_x, self.map_left_y = cv2.initUndistortRectifyMap(
            self.K_left, self.D_left, self.R_left, self.P_left,
            self.image_size, cv2.CV_32FC1
        )
        self.map_right_x, self.map_right_y = cv2.initUndistortRectifyMap(
            self.K_right, self.D_right, self.R_right, self.P_right,
            self.image_size, cv2.CV_32FC1
        )
        
        print(f"[Calibration] Size: {self.image_size}, Baseline: {self.baseline*1000:.1f}mm, fx: {self.fx:.1f}")
    
    def rectify(self, left: np.ndarray, right: np.ndarray) -> tuple:
        left_rect = cv2.remap(left, self.map_left_x, self.map_left_y, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right, self.map_right_x, self.map_right_y, cv2.INTER_LINEAR)
        return left_rect, right_rect
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = (self.baseline * self.fx) / disparity
            depth[disparity <= 0] = 0
            depth[np.isinf(depth)] = 0
        return depth


class GStreamerCapture:
    """GStreamer camera capture with exposure control"""
    
    def __init__(self, exposure_time: int = None, gain: float = None):
        """
        Args:
            exposure_time: Fixed exposure in nanoseconds (None = auto)
            gain: Fixed gain (None = auto)
        """
        if exposure_time is not None and gain is not None:
            pipeline = (
                f"nvarguscamerasrc sensor-id=0 "
                f"exposuretimerange='{exposure_time} {exposure_time}' "
                f"gainrange='{gain} {gain}' "
                f"! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 "
                f"! nvvidconv ! video/x-raw,format=BGRx ! videoconvert "
                f"! video/x-raw,format=BGR ! appsink drop=1"
            )
        else:
            pipeline = (
                "nvarguscamerasrc sensor-id=0 "
                "! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 "
                "! nvvidconv ! video/x-raw,format=BGRx ! videoconvert "
                "! video/x-raw,format=BGR ! appsink drop=1"
            )
        
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError("Camera failed to open")
        print("[Capture] Opened")
    
    def read(self) -> tuple:
        ret, frame = self.cap.read()
        if not ret:
            return False, None, None
        h, w = frame.shape[:2]
        left = frame[0:h//2, 0:w//2]
        right = frame[0:h//2, w//2:w]
        return True, left, right
    
    def release(self):
        self.cap.release()


def colorize_disparity(disparity: np.ndarray, max_disp: float = None) -> np.ndarray:
    """Convert disparity to color visualization"""
    if max_disp is None:
        max_disp = np.percentile(disparity[disparity > 0], 95) if np.any(disparity > 0) else 64
    
    disp_vis = np.clip(disparity, 0, max_disp)
    disp_vis = (disp_vis / max_disp * 255).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_MAGMA)
    disp_color[disparity <= 0] = [0, 0, 0]
    return disp_color


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', default='models/crestereo_360x640.engine', help='TensorRT engine path')
    parser.add_argument('--left-yaml', default='left.yaml', help='Left camera calibration')
    parser.add_argument('--right-yaml', default='right.yaml', help='Right camera calibration')
    parser.add_argument('--low-exposure', action='store_true', help='Use low exposure for headlight mode')
    args = parser.parse_args()
    
    # Initialize
    print("\n" + "="*60)
    print("CREStereo Stereo Pipeline")
    print("="*60)
    
    trt_model = TRTInference(args.engine)
    calib = StereoCalibration(args.left_yaml, args.right_yaml)
    
    # Exposure settings
    if args.low_exposure:
        print("[Mode] LOW EXPOSURE - Headlight detection mode")
        capture = GStreamerCapture(exposure_time=1000000, gain=1.0)  # 1ms, min gain
    else:
        print("[Mode] AUTO EXPOSURE - Normal mode")
        capture = GStreamerCapture()
    
    print("\nControls:")
    print("  'q' - Quit")
    print("  's' - Save frame")
    print("  'e' - Toggle exposure mode")
    print("="*60 + "\n")
    
    low_exposure = args.low_exposure
    frame_count = 0
    fps_start = time.time()
    fps = 0
    
    while True:
        ret, left, right = capture.read()
        if not ret:
            print("Failed to capture")
            continue
        
        # Rectify
        left_rect, right_rect = calib.rectify(left, right)
        
        # CREStereo inference
        t0 = time.time()
        disparity = trt_model.infer(left_rect, right_rect)
        inference_time = (time.time() - t0) * 1000
        
        # Calculate depth
        depth = calib.disparity_to_depth(disparity)
        
        # Stats
        valid = disparity > 0
        if np.any(valid):
            disp_mean = disparity[valid].mean()
            depth_valid = depth[valid]
            depth_mean = depth_valid[(depth_valid > 0.3) & (depth_valid < 15)].mean() if np.any((depth_valid > 0.3) & (depth_valid < 15)) else 0
        else:
            disp_mean = 0
            depth_mean = 0
        
        # FPS
        frame_count += 1
        if frame_count % 10 == 0:
            fps = 10.0 / (time.time() - fps_start)
            fps_start = time.time()
        
        # Visualize
        disp_color = colorize_disparity(disparity)
        
        # Resize for display
        left_small = cv2.resize(left_rect, (320, 180))
        disp_small = cv2.resize(disp_color, (320, 180))
        
        # Info overlay
        mode_text = "LOW EXP" if low_exposure else "AUTO"
        cv2.putText(left_small, f"Mode: {mode_text}", (10, 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(disp_small, f"FPS: {fps:.1f} | {inference_time:.0f}ms", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(disp_small, f"Disp: {disp_mean:.1f} | Depth: {depth_mean:.1f}m", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Combine views
        display = np.hstack([left_small, disp_small])
        cv2.imshow("CREStereo", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f"crestereo_left_{frame_count}.png", left_rect)
            cv2.imwrite(f"crestereo_disp_{frame_count}.png", disp_color)
            np.save(f"crestereo_depth_{frame_count}.npy", depth)
            print(f"Saved frame {frame_count}")
        elif key == ord('e'):
            # Toggle exposure
            capture.release()
            low_exposure = not low_exposure
            if low_exposure:
                capture = GStreamerCapture(exposure_time=1000000, gain=1.0)
                print("Switched to LOW EXPOSURE mode")
            else:
                capture = GStreamerCapture()
                print("Switched to AUTO EXPOSURE mode")
    
    capture.release()
    cv2.destroyAllWindows()
    print("Done")


if __name__ == '__main__':
    main()