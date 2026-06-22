#!/usr/bin/env python3
"""
Headlight Stereo Vision Pipeline
Capture → Split → Rectify → SGBM → Display

Camera arrangement in 1280x720 frame:
+--------+--------+
|  Left  | Right  |  (top row - we use these)
+--------+--------+
|  Cam2  |  Cam3  |  (bottom row - ignored)
+--------+--------+
Each sub-frame: 640x360
"""

import cv2
import numpy as np
import yaml
import os
from pathlib import Path


class StereoCalibration:
    """Load and manage stereo calibration from ROS yaml files"""
    
    def __init__(self, left_yaml_path: str, right_yaml_path: str):
        self.left_params = self._load_yaml(left_yaml_path)
        self.right_params = self._load_yaml(right_yaml_path)
        
        # Image size from calibration
        self.image_size = (
            self.left_params['image_width'],
            self.left_params['image_height']
        )
        
        # Camera matrices (K)
        self.K_left = np.array(self.left_params['camera_matrix']['data']).reshape(3, 3)
        self.K_right = np.array(self.right_params['camera_matrix']['data']).reshape(3, 3)
        
        # Distortion coefficients
        self.D_left = np.array(self.left_params['distortion_coefficients']['data'])
        self.D_right = np.array(self.right_params['distortion_coefficients']['data'])
        
        # Rectification matrices (R)
        self.R_left = np.array(self.left_params['rectification_matrix']['data']).reshape(3, 3)
        self.R_right = np.array(self.right_params['rectification_matrix']['data']).reshape(3, 3)
        
        # Projection matrices (P)
        self.P_left = np.array(self.left_params['projection_matrix']['data']).reshape(3, 4)
        self.P_right = np.array(self.right_params['projection_matrix']['data']).reshape(3, 4)
        
        # Calculate baseline from projection matrices
        # P_right[0,3] = -fx * baseline, so baseline = -P_right[0,3] / fx
        fx = self.P_right[0, 0]
        Tx = self.P_right[0, 3]
        self.baseline = -Tx / fx  # in meters (assuming calibration was done in meters)
        self.focal_length = fx
        
        # Compute rectification maps
        self.map_left_x, self.map_left_y = cv2.initUndistortRectifyMap(
            self.K_left, self.D_left, self.R_left, self.P_left,
            self.image_size, cv2.CV_32FC1
        )
        self.map_right_x, self.map_right_y = cv2.initUndistortRectifyMap(
            self.K_right, self.D_right, self.R_right, self.P_right,
            self.image_size, cv2.CV_32FC1
        )
        
        print(f"[Calibration] Loaded successfully")
        print(f"  Image size: {self.image_size}")
        print(f"  Baseline: {self.baseline*1000:.2f} mm")
        print(f"  Focal length: {self.focal_length:.2f} px")
    
    def _load_yaml(self, path: str) -> dict:
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    
    def rectify(self, left_img: np.ndarray, right_img: np.ndarray) -> tuple:
        """Rectify stereo pair"""
        left_rect = cv2.remap(left_img, self.map_left_x, self.map_left_y, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, self.map_right_x, self.map_right_y, cv2.INTER_LINEAR)
        return left_rect, right_rect
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        """Convert disparity map to depth in meters"""
        # depth = baseline * focal_length / disparity
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = (self.baseline * self.focal_length) / disparity
            depth[disparity <= 0] = 0
            depth[np.isinf(depth)] = 0
        return depth


class StereoMatcher:
    """SGBM stereo matcher with tunable parameters"""
    
    def __init__(self, min_disparity: int = 0, num_disparities: int = 64, block_size: int = 5):
        # Ensure num_disparities is divisible by 16
        num_disparities = (num_disparities // 16) * 16
        if num_disparities < 16:
            num_disparities = 16
            
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * 1 * block_size ** 2,    # 1 channel (grayscale)
            P2=32 * 1 * block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
        
        print(f"[StereoMatcher] SGBM initialized")
        print(f"  Disparities: {min_disparity} to {min_disparity + num_disparities}")
        print(f"  Block size: {block_size}")
    
    def compute(self, left_rect: np.ndarray, right_rect: np.ndarray) -> np.ndarray:
        """Compute disparity map from rectified stereo pair"""
        # Convert to grayscale if needed
        if len(left_rect.shape) == 3:
            left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_rect
            right_gray = right_rect
        
        # Compute disparity (returns fixed-point: divide by 16 for actual values)
        disparity = self.stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
        return disparity


class GStreamerCapture:
    """Capture from nvarguscamerasrc and split into stereo pair"""
    
    def __init__(self, sensor_id: int = 0, width: int = 1280, height: int = 720, framerate: int = 60):
        self.width = width
        self.height = height
        
        # Each camera in the 2x2 grid
        self.cam_width = width // 2   # 640
        self.cam_height = height // 2  # 360
        
        pipeline = (
            f"nvarguscamerasrc sensor-id={sensor_id} ! "
            f"video/x-raw(memory:NVMM),width={width},height={height},framerate={framerate}/1 ! "
            f"nvvidconv ! "
            f"video/x-raw,format=BGRx ! "
            f"videoconvert ! "
            f"video/x-raw,format=BGR ! "
            f"appsink drop=1"
        )
        
        print(f"[Capture] Opening pipeline...")
        print(f"  Full frame: {width}x{height}")
        print(f"  Per camera: {self.cam_width}x{self.cam_height}")
        
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera. Check nvarguscamerasrc.")
        
        print(f"[Capture] Camera opened successfully")
    
    def read(self) -> tuple:
        """Read frame and split into left/right"""
        ret, frame = self.cap.read()
        if not ret:
            return False, None, None
        
        # Split 2x2 grid - top-left is left camera, top-right is right camera
        left = frame[0:self.cam_height, 0:self.cam_width]
        right = frame[0:self.cam_height, self.cam_width:self.cam_width*2]
        
        return True, left, right
    
    def release(self):
        self.cap.release()


def draw_horizontal_lines(img: np.ndarray, num_lines: int = 10, color=(0, 255, 0)) -> np.ndarray:
    """Draw horizontal lines to verify rectification alignment"""
    result = img.copy()
    h = img.shape[0]
    step = h // (num_lines + 1)
    for i in range(1, num_lines + 1):
        y = i * step
        cv2.line(result, (0, y), (img.shape[1], y), color, 1)
    return result


def colorize_disparity(disparity: np.ndarray, max_disparity: int = 64) -> np.ndarray:
    """Convert disparity to colormap for visualization"""
    disp_vis = np.clip(disparity, 0, max_disparity)
    disp_vis = (disp_vis / max_disparity * 255).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    # Make invalid regions black
    disp_color[disparity <= 0] = [0, 0, 0]
    return disp_color


def main():
    # === CONFIGURATION ===
    CALIB_LEFT = "left.yaml"
    CALIB_RIGHT = "right.yaml"
    
    # Check if calibration files exist
    if not os.path.exists(CALIB_LEFT) or not os.path.exists(CALIB_RIGHT):
        print(f"ERROR: Calibration files not found!")
        print(f"  Expected: {CALIB_LEFT}, {CALIB_RIGHT}")
        print(f"  Current dir: {os.getcwd()}")
        return
    
    # Initialize components
    try:
        calib = StereoCalibration(CALIB_LEFT, CALIB_RIGHT)
        matcher = StereoMatcher(min_disparity=0, num_disparities=64, block_size=5)
        capture = GStreamerCapture(sensor_id=0, width=1280, height=720, framerate=60)
    except Exception as e:
        print(f"Initialization failed: {e}")
        return
    
    print("\n[Running] Press 'q' to quit, 's' to save current frame")
    print("          Press '+'/'-' to adjust num_disparities")
    
    num_disparities = 64
    frame_count = 0
    
    while True:
        ret, left, right = capture.read()
        if not ret:
            print("Failed to capture frame")
            break
        
        # Rectify
        left_rect, right_rect = calib.rectify(left, right)
        
        # Compute disparity
        disparity = matcher.compute(left_rect, right_rect)
        
        # Convert to depth (meters)
        depth = calib.disparity_to_depth(disparity)
        
        # Visualizations
        # 1. Side-by-side rectified with horizontal lines (verify alignment)
        left_lines = draw_horizontal_lines(left_rect)
        right_lines = draw_horizontal_lines(right_rect)
        rectified_view = np.hstack([left_lines, right_lines])
        
        # 2. Disparity colormap
        disp_color = colorize_disparity(disparity, num_disparities)
        
        # 3. Add depth info overlay on disparity
        # Sample center point depth
        cy, cx = disparity.shape[0] // 2, disparity.shape[1] // 2
        center_disp = disparity[cy, cx]
        center_depth = depth[cy, cx]
        cv2.putText(disp_color, f"Center: {center_depth:.2f}m (d={center_disp:.1f})", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Stack displays
        # Resize disparity to match rectified view width
        disp_resized = cv2.resize(disp_color, (rectified_view.shape[1], left_rect.shape[0]))
        display = np.vstack([rectified_view, disp_resized])
        
        # Show FPS
        cv2.putText(display, f"Frame: {frame_count}", (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("Stereo Pipeline", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frames
            cv2.imwrite(f"left_{frame_count}.png", left)
            cv2.imwrite(f"right_{frame_count}.png", right)
            cv2.imwrite(f"left_rect_{frame_count}.png", left_rect)
            cv2.imwrite(f"right_rect_{frame_count}.png", right_rect)
            cv2.imwrite(f"disparity_{frame_count}.png", disp_color)
            np.save(f"depth_{frame_count}.npy", depth)
            print(f"Saved frame {frame_count}")
        elif key == ord('+') or key == ord('='):
            num_disparities = min(256, num_disparities + 16)
            matcher = StereoMatcher(num_disparities=num_disparities)
        elif key == ord('-'):
            num_disparities = max(16, num_disparities - 16)
            matcher = StereoMatcher(num_disparities=num_disparities)
        
        frame_count += 1
    
    capture.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()