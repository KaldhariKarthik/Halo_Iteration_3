#!/usr/bin/env python3
"""
ROS2 Stereo Point Cloud Publisher with CREStereo
Publishes dense point cloud to /stereo/points for visualization in RViz2

Run: python3 stereo_pointcloud_ros.py
Then: rviz2 -> Add -> PointCloud2 -> /stereo/points -> Fixed Frame: camera_link
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField, Image
from std_msgs.msg import Header
import numpy as np
import cv2
import yaml
import time
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


class TRTInference:
    """TensorRT inference for CREStereo"""
    
    def __init__(self, engine_path: str):
        self.logger = trt.Logger(trt.Logger.WARNING)
        
        print(f"[TRT] Loading engine: {engine_path}")
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        self.input_names = []
        self.output_names = []
        self.inputs = []
        self.outputs = []
        self.stream = cuda.Stream()
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = self.engine.get_tensor_shape(name)
            size = trt.volume(shape)
            
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
                self.inputs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
            else:
                self.output_names.append(name)
                self.outputs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
        
        print(f"[TRT] Loaded - Inputs: {[i['shape'] for i in self.inputs]}, Output: {self.outputs[0]['shape']}")
    
    def infer(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        left = self._preprocess(left_img)
        right = self._preprocess(right_img)
        
        np.copyto(self.inputs[0]['host'], left.ravel())
        np.copyto(self.inputs[1]['host'], right.ravel())
        
        for inp in self.inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], self.stream)
        
        for i, name in enumerate(self.input_names):
            self.context.set_tensor_address(name, self.inputs[i]['device'])
        for i, name in enumerate(self.output_names):
            self.context.set_tensor_address(name, self.outputs[i]['device'])
        
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
        
        self.stream.synchronize()
        
        output = self.outputs[0]['host'].reshape(self.outputs[0]['shape'])
        return output[0, 0].copy()
    
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        _, c, h, w = self.inputs[0]['shape']
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, 0)
        return np.ascontiguousarray(img)


class StereoPointCloudNode(Node):
    def __init__(self):
        super().__init__('stereo_pointcloud')
        
        # Publishers
        self.pc_pub = self.create_publisher(PointCloud2, '/stereo/points', 10)
        self.depth_pub = self.create_publisher(Image, '/stereo/depth', 10)
        self.left_pub = self.create_publisher(Image, '/stereo/left/image_rect', 10)
        
        # Load calibration
        self.load_calibration('left.yaml', 'right.yaml')
        
        # CREStereo TensorRT
        self.trt_model = TRTInference('models/crestereo_360x640.engine')
        
        # GStreamer capture
        self.setup_capture()
        
        # Timer for processing (10 Hz - CREStereo is slower)
        self.timer = self.create_timer(1.0/10.0, self.timer_callback)
        
        self.frame_count = 0
        self.last_time = time.time()
        
        self.get_logger().info('Point Cloud Node started')
        self.get_logger().info('Publishing to /stereo/points, /stereo/depth, /stereo/left/image_rect')
    
    def load_calibration(self, left_yaml: str, right_yaml: str):
        with open(left_yaml, 'r') as f:
            left_params = yaml.safe_load(f)
        with open(right_yaml, 'r') as f:
            right_params = yaml.safe_load(f)
        
        self.image_size = (left_params['image_width'], left_params['image_height'])
        
        self.K_left = np.array(left_params['camera_matrix']['data']).reshape(3, 3)
        self.D_left = np.array(left_params['distortion_coefficients']['data'])
        self.R_left = np.array(left_params['rectification_matrix']['data']).reshape(3, 3)
        self.P_left = np.array(left_params['projection_matrix']['data']).reshape(3, 4)
        self.P_right = np.array(right_params['projection_matrix']['data']).reshape(3, 4)
        
        self.K_right = np.array(right_params['camera_matrix']['data']).reshape(3, 3)
        self.D_right = np.array(right_params['distortion_coefficients']['data'])
        self.R_right = np.array(right_params['rectification_matrix']['data']).reshape(3, 3)
        
        # Camera intrinsics from projection matrix
        self.fx = self.P_left[0, 0]
        self.fy = self.P_left[1, 1]
        self.cx = self.P_left[0, 2]
        self.cy = self.P_left[1, 2]
        self.baseline = -self.P_right[0, 3] / self.P_right[0, 0]
        
        # Rectification maps
        self.map_left_x, self.map_left_y = cv2.initUndistortRectifyMap(
            self.K_left, self.D_left, self.R_left, self.P_left,
            self.image_size, cv2.CV_32FC1
        )
        self.map_right_x, self.map_right_y = cv2.initUndistortRectifyMap(
            self.K_right, self.D_right, self.R_right, self.P_right,
            self.image_size, cv2.CV_32FC1
        )
        
        self.get_logger().info(f'Calibration loaded: {self.image_size}, baseline={self.baseline*1000:.1f}mm')
    
    def setup_capture(self):
        pipeline = (
            "nvarguscamerasrc sensor-id=0 ! "
            "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=1"
        )
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            self.get_logger().error('Failed to open camera!')
            raise RuntimeError("Camera failed")
        self.get_logger().info('Camera opened')
    
    def timer_callback(self):
        t_start = time.time()
        
        ret, frame = self.cap.read()
        t_capture = time.time()
        
        if not ret:
            return
        
        # Split stereo
        h, w = frame.shape[:2]
        left = frame[0:h//2, 0:w//2]
        right = frame[0:h//2, w//2:w]
        
        # Rectify
        left_rect = cv2.remap(left, self.map_left_x, self.map_left_y, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right, self.map_right_x, self.map_right_y, cv2.INTER_LINEAR)
        t_rectify = time.time()
        
        # Inference
        disparity = self.trt_model.infer(left_rect, right_rect)
        t_infer = time.time()
        
        # Generate point cloud
        points, colors = self.disparity_to_pointcloud(disparity, left_rect)
        t_pointcloud = time.time()
        
        # Depth from disparity
        depth = self.disparity_to_depth(disparity)
        t_depth = time.time()
        
        # Publish all
        stamp = self.get_clock().now().to_msg()
        
        pc_msg = self.create_pointcloud_msg(points, colors, stamp)
        self.pc_pub.publish(pc_msg)
        
        depth_msg = self.create_depth_msg(depth, stamp)
        self.depth_pub.publish(depth_msg)
        
        left_msg = self.create_image_msg(left_rect, stamp)
        self.left_pub.publish(left_msg)
        t_publish = time.time()
        
        # Detailed timing
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            print(f"Capture: {(t_capture-t_start)*1000:.0f}ms | "
                f"Rectify: {(t_rectify-t_capture)*1000:.0f}ms | "
                f"Infer: {(t_infer-t_rectify)*1000:.0f}ms | "
                f"PC({len(points)}pts): {(t_pointcloud-t_infer)*1000:.0f}ms | "
                f"Depth: {(t_depth-t_pointcloud)*1000:.0f}ms | "
                f"Publish: {(t_publish-t_depth)*1000:.0f}ms | "
                f"Total: {(t_publish-t_start)*1000:.0f}ms")
    
    def disparity_to_depth(self, disparity: np.ndarray) -> np.ndarray:
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = (self.baseline * self.fx) / disparity
            depth[disparity <= 0] = 0
            depth[np.isinf(depth)] = 0
        return depth.astype(np.float32)
    
    def disparity_to_pointcloud(self, disparity: np.ndarray, color_img: np.ndarray,
                                 min_depth: float = 0.3, max_depth: float = 15.0,
                                 downsample: int = 4) -> tuple:
        h, w = disparity.shape
        
        # Downsample for performance - take every Nth pixel
        disparity_ds = disparity[::downsample, ::downsample]
        color_ds = color_img[::downsample, ::downsample]
        h_ds, w_ds = disparity_ds.shape
        
        u, v = np.meshgrid(np.arange(w_ds) * downsample, np.arange(h_ds) * downsample)
        
        depth = self.disparity_to_depth(disparity_ds)
        valid = (depth > min_depth) & (depth < max_depth)
        
        z = depth[valid]
        x = (u[valid] - self.cx) * z / self.fx
        y = (v[valid] - self.cy) * z / self.fy
        
        points = np.stack([z, -x, -y], axis=-1)  # Camera frame: Z forward, X right, Y down -> ROS: X forward, Y left, Z up
        
        colors = color_ds[valid]
        # If grayscale (1D array), expand to 3 channels
        if len(colors.shape) == 1:
            colors = np.stack([colors, colors, colors], axis=-1)
        
        return points.astype(np.float32), colors.astype(np.uint8)
    
    def create_pointcloud_msg(self, points: np.ndarray, colors: np.ndarray, stamp) -> PointCloud2:
        """Create PointCloud2 message with XYZ and RGB"""
        msg = PointCloud2()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = 'camera_link'
        
        msg.height = 1
        msg.width = len(points)
        
        # Fields: x, y, z, rgb
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1),
        ]
        
        msg.is_bigendian = False
        msg.point_step = 16  # 4 floats * 4 bytes
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        
        # Pack data efficiently using numpy
        # Colors are BGR, convert to packed RGB uint32
        r = colors[:, 2].astype(np.uint32)
        g = colors[:, 1].astype(np.uint32)
        b = colors[:, 0].astype(np.uint32)
        rgb_packed = (r << 16) | (g << 8) | b
        
        # Create structured array for efficient packing
        cloud_data = np.zeros(len(points), dtype=[
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('rgb', np.uint32)
        ])
        cloud_data['x'] = points[:, 0]
        cloud_data['y'] = points[:, 1]
        cloud_data['z'] = points[:, 2]
        cloud_data['rgb'] = rgb_packed
        
        msg.data = cloud_data.tobytes()
        
        return msg
    
    def create_depth_msg(self, depth: np.ndarray, stamp) -> Image:
        """Create depth image message (32FC1)"""
        msg = Image()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = 'camera_link'
        
        msg.height, msg.width = depth.shape
        msg.encoding = '32FC1'
        msg.is_bigendian = False
        msg.step = msg.width * 4
        msg.data = depth.tobytes()
        
        return msg
    
    def create_image_msg(self, img: np.ndarray, stamp) -> Image:
        """Create BGR image message"""
        msg = Image()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = 'camera_link'
        
        msg.height, msg.width = img.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = False
        msg.step = msg.width * 3
        msg.data = img.tobytes()
        
        return msg
    
    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = StereoPointCloudNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()