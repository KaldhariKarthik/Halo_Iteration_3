#!/usr/bin/env python3
"""
Headlight Stereo Vision Pipeline - VPI 3 GPU Accelerated
Capture → Split → Rectify → VPI Stereo (GPU) → Display

Run with: python3 stereo_pipeline_vpi.py
"""

import cv2
import numpy as np
import yaml
import os
import time

try:
    import vpi
    print(f"[VPI] Loaded successfully")
    VPI_AVAILABLE = True
except ImportError:
    print("[ERROR] VPI not available. Install with: sudo apt install python3.10-vpi3")
    VPI_AVAILABLE = False
    exit(1)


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
        fx = self.P_right[0, 0]
        Tx = self.P_right[0, 3]
        self.baseline = -Tx / fx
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
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = (self.baseline * self.focal_length) / disparity
            depth[disparity <= 0] = 0
            depth[np.isinf(depth)] = 0
        return depth


class VPIStereoMatcher:
    """VPI 3 GPU-accelerated stereo matcher"""
    
    def __init__(self, image_size: tuple, max_disparity: int = 64, backend: str = "cuda"):
        """
        Args:
            image_size: (width, height)
            max_disparity: Maximum disparity
            backend: "cuda" for GPU, "ofa" for OFA+PVA+VIC, "pva" for PVA+NVENC+VIC
        """
        self.width, self.height = image_size
        self.max_disparity = max_disparity
        self.backend_name = backend
        
        # Select backend
        if backend == "cuda":
            self.backend = vpi.Backend.CUDA
        elif backend == "ofa":
            self.backend = vpi.Backend.OFA  # OFA+PVA+VIC - hardware accelerated
        elif backend == "pva":
            self.backend = vpi.Backend.PVA  # PVA+NVENC+VIC
        else:
            self.backend = vpi.Backend.CPU
        
        # VPI 3 stereo parameters - tuned for quality
        self.window_size = 5
        self.p1 = 5        # Penalty for disparity change of +/-1 (higher = smoother)
        self.p2 = 100      # Penalty for disparity change > 1 (higher = fewer jumps)
        self.quality = 8   # 1-8, max quality
        
        print(f"[VPI Stereo] Initialized")
        print(f"  Backend: {backend.upper()}")
        print(f"  Max disparity: {self.max_disparity}")
        print(f"  Window size: {self.window_size}")
    
    def compute(self, left_rect: np.ndarray, right_rect: np.ndarray) -> np.ndarray:
        """Compute disparity using VPI 3 on GPU"""
        
        # Convert to grayscale if needed
        if len(left_rect.shape) == 3:
            left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_rect
            right_gray = right_rect
        
        # VPI 3 stereodisp accepts 8-bit or 16-bit input
        # For CUDA backend, 8-bit works fine
        # Wrap numpy arrays as VPI images
        vpi_left = vpi.asimage(left_gray)
        vpi_right = vpi.asimage(right_gray)
        
        # Compute stereo disparity using VPI 3 API
        disparity_vpi = vpi.stereodisp(
            vpi_left, 
            vpi_right,
            backend=self.backend,
            window=self.window_size,
            maxdisp=self.max_disparity,
            p1=self.p1,
            p2=self.p2,
            quality=self.quality,
            includediagonals=True
        )
        
        # Convert back to numpy
        # VPI returns disparity in Q10.5 fixed-point format
        with disparity_vpi.rlock_cpu() as data:
            disparity_raw = np.array(data, copy=True)
        
        # Convert from Q10.5 fixed-point to float
        # Divide by 32 (2^5) to get actual disparity values
        disparity = disparity_raw.astype(np.float32) / 32.0
        
        # Invalid pixels are negative or very high, set to 0
        disparity[disparity < 0] = 0
        disparity[disparity >= self.max_disparity - 1] = 0
        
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


class DisparityFilter:
    """Post-processing filters to clean up disparity map"""
    
    def __init__(self, use_wls: bool = True, use_bilateral: bool = True):
        self.use_wls = use_wls
        self.use_bilateral = use_bilateral
        
        # WLS filter parameters
        self.wls_lambda = 8000   # Regularization, higher = smoother
        self.wls_sigma = 1.5    # Edge sensitivity
        
        # Bilateral filter parameters  
        self.bilateral_d = 5         # Diameter of pixel neighborhood
        self.bilateral_sigma_color = 50
        self.bilateral_sigma_space = 50
        
        # Try to create WLS filter if available
        self.wls_filter = None
        if use_wls:
            try:
                # WLS requires a matcher to create - we'll create a dummy SGBM
                dummy_matcher = cv2.StereoSGBM_create(numDisparities=64, blockSize=5)
                self.wls_filter = cv2.ximgproc.createDisparityWLSFilterGeneric(False)
                self.wls_filter.setLambda(self.wls_lambda)
                self.wls_filter.setSigmaColor(self.wls_sigma)
                print("[Filter] WLS filter enabled")
            except AttributeError:
                print("[Filter] WLS filter not available (need opencv-contrib)")
                self.use_wls = False
    
    def apply(self, disparity: np.ndarray, left_img: np.ndarray) -> np.ndarray:
        """Apply post-processing filters to disparity map"""
        result = disparity.copy()
        
        # Convert to proper format for filtering
        # Median filter first to remove salt-and-pepper noise
        disp_8u = np.clip(result, 0, 255).astype(np.uint8)
        disp_8u = cv2.medianBlur(disp_8u, 5)
        result = disp_8u.astype(np.float32)
        
        # WLS filter - edge-aware smoothing using left image as guide
        if self.use_wls and self.wls_filter is not None:
            try:
                # WLS expects 16-bit signed disparity
                disp_16s = (result * 16).astype(np.int16)
                left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY) if len(left_img.shape) == 3 else left_img
                filtered = self.wls_filter.filter(disp_16s, left_gray)
                result = filtered.astype(np.float32) / 16.0
            except Exception as e:
                pass  # WLS failed, continue with other filters
        
        # Bilateral filter - smooths while preserving edges
        if self.use_bilateral:
            result_8u = np.clip(result, 0, 255).astype(np.uint8)
            result_8u = cv2.bilateralFilter(result_8u, 
                                            self.bilateral_d, 
                                            self.bilateral_sigma_color, 
                                            self.bilateral_sigma_space)
            result = result_8u.astype(np.float32)
        
        # Restore invalid regions
        result[disparity <= 0] = 0
        
        return result


def colorize_disparity(disparity: np.ndarray, max_disparity: int = 64) -> np.ndarray:
    """Convert disparity to colormap for visualization"""
    disp_vis = np.clip(disparity, 0, max_disparity)
    disp_vis = (disp_vis / max_disparity * 255).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    disp_color[disparity <= 0] = [0, 0, 0]
    return disp_color


def main():
    # === CONFIGURATION ===
    CALIB_LEFT = "left.yaml"
    CALIB_RIGHT = "right.yaml"
    USE_BACKEND = "cuda"  # "cuda", "pva", or "cpu"
    MAX_DISPARITY = 64    # 64, 128, or 256
    
    # Check if calibration files exist
    if not os.path.exists(CALIB_LEFT) or not os.path.exists(CALIB_RIGHT):
        print(f"ERROR: Calibration files not found!")
        print(f"  Expected: {CALIB_LEFT}, {CALIB_RIGHT}")
        print(f"  Current dir: {os.getcwd()}")
        return
    
    # Initialize components
    try:
        calib = StereoCalibration(CALIB_LEFT, CALIB_RIGHT)
        matcher = VPIStereoMatcher(
            image_size=calib.image_size, 
            max_disparity=MAX_DISPARITY,
            backend=USE_BACKEND
        )
        disp_filter = DisparityFilter(use_wls=True, use_bilateral=True)
        capture = GStreamerCapture(sensor_id=0, width=1280, height=720, framerate=60)
    except Exception as e:
        print(f"Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*50)
    print("[Running] VPI GPU-Accelerated Stereo Pipeline")
    print("="*50)
    print("Controls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    print("  'b' - Toggle backend (CUDA/OFA/CPU)")
    print("  'f' - Toggle post-processing filter")
    print("="*50 + "\n")
    
    frame_count = 0
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0
    filter_enabled = True
    
    backends = ["cuda", "ofa", "cpu"]  # ofa = OFA+PVA+VIC hardware acceleration
    backend_idx = 0
    
    while True:
        ret, left, right = capture.read()
        if not ret:
            print("Failed to capture frame")
            break
        
        # Rectify (still on CPU - could optimize with VPI remap too)
        left_rect, right_rect = calib.rectify(left, right)
        
        # Compute disparity on GPU
        t_start = time.perf_counter()
        disparity_raw = matcher.compute(left_rect, right_rect)
        t_stereo = (time.perf_counter() - t_start) * 1000
        
        # Apply post-processing filter
        t_filter = 0
        if filter_enabled:
            t_start = time.perf_counter()
            disparity = disp_filter.apply(disparity_raw, left_rect)
            t_filter = (time.perf_counter() - t_start) * 1000
        else:
            disparity = disparity_raw
        
        # Convert to depth
        depth = calib.disparity_to_depth(disparity)
        
        # FPS calculation
        fps_frame_count += 1
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            current_fps = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time = time.time()
        
        # Visualizations
        left_lines = draw_horizontal_lines(left_rect)
        right_lines = draw_horizontal_lines(right_rect)
        rectified_view = np.hstack([left_lines, right_lines])
        
        disp_color = colorize_disparity(disparity, MAX_DISPARITY)
        
        # Depth info overlay
        cy, cx = disparity.shape[0] // 2, disparity.shape[1] // 2
        center_disp = disparity[cy, cx]
        center_depth = depth[cy, cx]
        
        # Info text on disparity
        info_text = [
            f"Backend: {matcher.backend_name.upper()} | Filter: {'ON' if filter_enabled else 'OFF'}",
            f"FPS: {current_fps:.1f}",
            f"Stereo: {t_stereo:.1f}ms | Filter: {t_filter:.1f}ms",
            f"Center: {center_depth:.2f}m (d={center_disp:.1f})"
        ]
        
        for i, text in enumerate(info_text):
            cv2.putText(disp_color, text, (10, 25 + i*25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Stack displays
        disp_resized = cv2.resize(disp_color, (rectified_view.shape[1], left_rect.shape[0]))
        display = np.vstack([rectified_view, disp_resized])
        
        cv2.imshow("VPI Stereo Pipeline", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f"left_{frame_count}.png", left)
            cv2.imwrite(f"right_{frame_count}.png", right)
            cv2.imwrite(f"left_rect_{frame_count}.png", left_rect)
            cv2.imwrite(f"right_rect_{frame_count}.png", right_rect)
            cv2.imwrite(f"disparity_{frame_count}.png", disp_color)
            np.save(f"depth_{frame_count}.npy", depth)
            print(f"Saved frame {frame_count}")
        elif key == ord('b'):
            # Toggle backend
            backend_idx = (backend_idx + 1) % len(backends)
            new_backend = backends[backend_idx]
            print(f"Switching to backend: {new_backend}")
            try:
                matcher = VPIStereoMatcher(
                    image_size=calib.image_size,
                    max_disparity=MAX_DISPARITY,
                    backend=new_backend
                )
            except Exception as e:
                print(f"Failed to switch backend: {e}")
                backend_idx = (backend_idx - 1) % len(backends)
        elif key == ord('f'):
            # Toggle filter
            filter_enabled = not filter_enabled
            print(f"Filter: {'ON' if filter_enabled else 'OFF'}")
        
        frame_count += 1
    
    capture.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()