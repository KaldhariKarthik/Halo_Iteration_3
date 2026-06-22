#!/usr/bin/env python3
"""
Stereo to Point Cloud
Converts disparity map to 3D point cloud for validation

Outputs:
- Real-time Open3D visualization (if available)
- PLY file export for viewing in MeshLab/CloudCompare
"""

import cv2
import numpy as np
import yaml
import os
import time

try:
    import vpi
    print("[VPI] Loaded")
except ImportError:
    print("[ERROR] VPI not available")
    exit(1)

# Check for Open3D (optional, for real-time viz)
try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
    print("[Open3D] Available for real-time visualization")
except ImportError:
    OPEN3D_AVAILABLE = False
    print("[Open3D] Not available - will export PLY files instead")


class StereoCalibration:
    def __init__(self, left_yaml_path: str, right_yaml_path: str):
        self.left_params = self._load_yaml(left_yaml_path)
        self.right_params = self._load_yaml(right_yaml_path)
        
        self.image_size = (
            self.left_params['image_width'],
            self.left_params['image_height']
        )
        
        self.K_left = np.array(self.left_params['camera_matrix']['data']).reshape(3, 3)
        self.K_right = np.array(self.right_params['camera_matrix']['data']).reshape(3, 3)
        self.D_left = np.array(self.left_params['distortion_coefficients']['data'])
        self.D_right = np.array(self.right_params['distortion_coefficients']['data'])
        self.R_left = np.array(self.left_params['rectification_matrix']['data']).reshape(3, 3)
        self.R_right = np.array(self.right_params['rectification_matrix']['data']).reshape(3, 3)
        self.P_left = np.array(self.left_params['projection_matrix']['data']).reshape(3, 4)
        self.P_right = np.array(self.right_params['projection_matrix']['data']).reshape(3, 4)
        
        fx = self.P_right[0, 0]
        Tx = self.P_right[0, 3]
        self.baseline = -Tx / fx
        self.focal_length = fx
        
        # For point cloud: extract from projection matrix
        self.fx = self.P_left[0, 0]
        self.fy = self.P_left[1, 1]
        self.cx = self.P_left[0, 2]
        self.cy = self.P_left[1, 2]
        
        self.map_left_x, self.map_left_y = cv2.initUndistortRectifyMap(
            self.K_left, self.D_left, self.R_left, self.P_left,
            self.image_size, cv2.CV_32FC1
        )
        self.map_right_x, self.map_right_y = cv2.initUndistortRectifyMap(
            self.K_right, self.D_right, self.R_right, self.P_right,
            self.image_size, cv2.CV_32FC1
        )
        
        # Q matrix for reprojectImageTo3D
        self.Q = np.array([
            [1, 0, 0, -self.cx],
            [0, 1, 0, -self.cy],
            [0, 0, 0, self.fx],
            [0, 0, -1/self.baseline, 0]
        ], dtype=np.float64)
        
        print(f"[Calibration] fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}")
        print(f"[Calibration] Baseline: {self.baseline*1000:.2f}mm")
    
    def _load_yaml(self, path: str) -> dict:
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    
    def rectify(self, left_img: np.ndarray, right_img: np.ndarray) -> tuple:
        left_rect = cv2.remap(left_img, self.map_left_x, self.map_left_y, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, self.map_right_x, self.map_right_y, cv2.INTER_LINEAR)
        return left_rect, right_rect
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = (self.baseline * self.focal_length) / disparity
            depth[disparity <= 0] = 0
            depth[np.isinf(depth)] = 0
        return depth
    
    def disparity_to_pointcloud(self, disparity: np.ndarray, color_img: np.ndarray = None,
                                 max_depth: float = 20.0, min_depth: float = 0.5) -> tuple:
        """
        Convert disparity map to 3D point cloud.
        
        Args:
            disparity: Disparity map (float32)
            color_img: Color image for point colors (BGR)
            max_depth: Maximum depth to include (meters)
            min_depth: Minimum depth to include (meters)
        
        Returns:
            points: Nx3 array of XYZ coordinates
            colors: Nx3 array of RGB colors (0-1 range)
        """
        h, w = disparity.shape
        
        # Create mesh grid for pixel coordinates
        u = np.arange(w)
        v = np.arange(h)
        u, v = np.meshgrid(u, v)
        
        # Calculate depth from disparity
        depth = self.disparity_to_depth(disparity)
        
        # Filter valid depths
        valid = (depth > min_depth) & (depth < max_depth) & (disparity > 0)
        
        # Calculate 3D coordinates
        # X = (u - cx) * depth / fx
        # Y = (v - cy) * depth / fy
        # Z = depth
        z = depth[valid]
        x = (u[valid] - self.cx) * z / self.fx
        y = (v[valid] - self.cy) * z / self.fy
        
        points = np.stack([x, y, z], axis=-1)
        
        # Get colors
        if color_img is not None:
            if len(color_img.shape) == 3:
                colors = color_img[valid] / 255.0
                colors = colors[:, ::-1]  # BGR to RGB
            else:
                gray = color_img[valid] / 255.0
                colors = np.stack([gray, gray, gray], axis=-1)
        else:
            # Color by depth
            depth_normalized = (z - min_depth) / (max_depth - min_depth)
            depth_normalized = np.clip(depth_normalized, 0, 1)
            colors = np.zeros((len(z), 3))
            colors[:, 0] = depth_normalized  # R increases with distance
            colors[:, 2] = 1 - depth_normalized  # B decreases with distance
        
        return points, colors


class VPIStereoMatcher:
    def __init__(self, image_size: tuple, max_disparity: int = 64, backend: str = "cuda"):
        self.width, self.height = image_size
        self.max_disparity = max_disparity
        self.backend_name = backend
        
        if backend == "cuda":
            self.backend = vpi.Backend.CUDA
        else:
            self.backend = vpi.Backend.CPU
        
        self.window_size = 5
        self.p1 = 5
        self.p2 = 100
        self.quality = 8
    
    def compute(self, left_rect: np.ndarray, right_rect: np.ndarray) -> np.ndarray:
        if len(left_rect.shape) == 3:
            left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_rect
            right_gray = right_rect
        
        vpi_left = vpi.asimage(left_gray)
        vpi_right = vpi.asimage(right_gray)
        
        disparity_vpi = vpi.stereodisp(
            vpi_left, vpi_right,
            backend=self.backend,
            window=self.window_size,
            maxdisp=self.max_disparity,
            p1=self.p1, p2=self.p2,
            quality=self.quality,
            includediagonals=True
        )
        
        with disparity_vpi.rlock_cpu() as data:
            disparity_raw = np.array(data, copy=True)
        
        disparity = disparity_raw.astype(np.float32) / 32.0
        disparity[disparity < 0] = 0
        disparity[disparity >= self.max_disparity - 1] = 0
        
        return disparity


class DisparityFilter:
    def __init__(self):
        self.bilateral_d = 5
        self.bilateral_sigma_color = 50
        self.bilateral_sigma_space = 50
    
    def apply(self, disparity: np.ndarray, left_img: np.ndarray) -> np.ndarray:
        result = disparity.copy()
        disp_8u = np.clip(result, 0, 255).astype(np.uint8)
        disp_8u = cv2.medianBlur(disp_8u, 5)
        disp_8u = cv2.bilateralFilter(disp_8u, self.bilateral_d,
                                       self.bilateral_sigma_color,
                                       self.bilateral_sigma_space)
        result = disp_8u.astype(np.float32)
        result[disparity <= 0] = 0
        return result


class GStreamerCapture:
    def __init__(self, sensor_id: int = 0, width: int = 1280, height: int = 720, framerate: int = 60):
        self.cam_width = width // 2
        self.cam_height = height // 2
        
        pipeline = (
            f"nvarguscamerasrc sensor-id={sensor_id} ! "
            f"video/x-raw(memory:NVMM),width={width},height={height},framerate={framerate}/1 ! "
            f"nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            f"video/x-raw,format=BGR ! appsink drop=1"
        )
        
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera")
        print(f"[Capture] Opened {self.cam_width}x{self.cam_height}")
    
    def read(self):
        ret, frame = self.cap.read()
        if not ret:
            return False, None, None
        left = frame[0:self.cam_height, 0:self.cam_width]
        right = frame[0:self.cam_height, self.cam_width:self.cam_width*2]
        return True, left, right
    
    def release(self):
        self.cap.release()


def save_ply(filename: str, points: np.ndarray, colors: np.ndarray):
    """Save point cloud to PLY file"""
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        colors_uint8 = (colors * 255).astype(np.uint8)
        for i in range(len(points)):
            f.write(f"{points[i,0]:.4f} {points[i,1]:.4f} {points[i,2]:.4f} "
                   f"{colors_uint8[i,0]} {colors_uint8[i,1]} {colors_uint8[i,2]}\n")
    
    print(f"[PLY] Saved {len(points)} points to {filename}")


def colorize_disparity(disparity: np.ndarray, max_disparity: int = 64) -> np.ndarray:
    disp_vis = np.clip(disparity, 0, max_disparity)
    disp_vis = (disp_vis / max_disparity * 255).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)
    disp_color[disparity <= 0] = [0, 0, 0]
    return disp_color


def main():
    CALIB_LEFT = "left.yaml"
    CALIB_RIGHT = "right.yaml"
    
    if not os.path.exists(CALIB_LEFT) or not os.path.exists(CALIB_RIGHT):
        print("ERROR: Calibration files not found!")
        return
    
    # Initialize
    calib = StereoCalibration(CALIB_LEFT, CALIB_RIGHT)
    matcher = VPIStereoMatcher(image_size=calib.image_size, max_disparity=64)
    disp_filter = DisparityFilter()
    capture = GStreamerCapture()
    
    # Open3D visualizer (if available)
    vis = None
    pcd = None
    if OPEN3D_AVAILABLE:
        vis = o3d.visualization.Visualizer()
        vis.create_window("Point Cloud", width=800, height=600)
        pcd = o3d.geometry.PointCloud()
        vis.add_geometry(pcd)
        
        # Set initial view
        ctr = vis.get_view_control()
        ctr.set_zoom(0.5)
    
    print("\n" + "="*50)
    print("Stereo to Point Cloud")
    print("="*50)
    print("Controls:")
    print("  'q' - Quit")
    print("  's' - Save PLY file")
    print("  'p' - Print point cloud stats")
    print("  '+'/'-' - Adjust max depth")
    print("="*50 + "\n")
    
    frame_count = 0
    max_depth = 10.0  # meters
    min_depth = 0.3   # meters
    
    while True:
        ret, left, right = capture.read()
        if not ret:
            break
        
        # Pipeline
        left_rect, right_rect = calib.rectify(left, right)
        disparity_raw = matcher.compute(left_rect, right_rect)
        disparity = disp_filter.apply(disparity_raw, left_rect)
        
        # Generate point cloud
        points, colors = calib.disparity_to_pointcloud(
            disparity, left_rect,
            max_depth=max_depth, min_depth=min_depth
        )
        
        # Update Open3D visualizer
        if OPEN3D_AVAILABLE and vis is not None and len(points) > 0:
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd.colors = o3d.utility.Vector3dVector(colors)
            vis.update_geometry(pcd)
            vis.poll_events()
            vis.update_renderer()
        
        # 2D visualization
        disp_color = colorize_disparity(disparity, 64)
        
        # Info overlay
        info = [
            f"Points: {len(points):,}",
            f"Depth range: {min_depth:.1f}-{max_depth:.1f}m",
            f"Frame: {frame_count}"
        ]
        for i, text in enumerate(info):
            cv2.putText(disp_color, text, (10, 25 + i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        
        display = np.hstack([left_rect, disp_color])
        cv2.imshow("Stereo + Disparity", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"pointcloud_{frame_count}.ply"
            save_ply(filename, points, colors)
        elif key == ord('p'):
            if len(points) > 0:
                print(f"\n[Stats] Points: {len(points):,}")
                print(f"  X range: {points[:,0].min():.2f} to {points[:,0].max():.2f} m")
                print(f"  Y range: {points[:,1].min():.2f} to {points[:,1].max():.2f} m")
                print(f"  Z range: {points[:,2].min():.2f} to {points[:,2].max():.2f} m")
        elif key == ord('+') or key == ord('='):
            max_depth = min(50.0, max_depth + 2.0)
            print(f"Max depth: {max_depth:.1f}m")
        elif key == ord('-'):
            max_depth = max(2.0, max_depth - 2.0)
            print(f"Max depth: {max_depth:.1f}m")
        
        frame_count += 1
    
    capture.release()
    cv2.destroyAllWindows()
    if vis is not None:
        vis.destroy_window()


if __name__ == "__main__":
    main()