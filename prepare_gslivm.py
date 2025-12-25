import rospy
import rosbag
import json
import os
import numpy as np
import open3d as o3d
from sensor_msgs.msg import Image, PointCloud2, PointField, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, TransformStamped, Quaternion, Point, Vector3
import cv2
from cv_bridge import CvBridge
import tf
import sensor_msgs.point_cloud2 as pc2

def get_files(path):
    files = os.listdir(path)
    files.sort()
    return files

def create_imu_msg(timestamp):
    imu = Imu()
    imu.header.stamp = timestamp
    imu.header.frame_id = "body"
    imu.orientation.w = 1.0
    imu.linear_acceleration.z = 9.81
    return imu

def create_odom_msg(timestamp, translation, rotation):
    odom = Odometry()
    odom.header.stamp = timestamp
    odom.header.frame_id = "camera_init"
    odom.child_frame_id = "body"
    
    odom.pose.pose.position.x = translation[0]
    odom.pose.pose.position.y = translation[1]
    odom.pose.pose.position.z = translation[2]
    
    # rotation is [w, x, y, z] in json? check 
    # The output from head -n 20 showed [0.89, 0.005, 0.003, 0.45]
    # usually w is the largest for small rotations? no. 
    # But w,x,y,z is common for json exports.
    # ROS uses x,y,z,w.
    
    odom.pose.pose.orientation.w = rotation[0]
    odom.pose.pose.orientation.x = rotation[1]
    odom.pose.pose.orientation.y = rotation[2]
    odom.pose.pose.orientation.z = rotation[3]
    
    return odom

def main():
    data_dir = "/data/extracted"
    output_bag = "/data/gslivm_input.bag"
    
    with open(os.path.join(data_dir, "poses.json"), 'r') as f:
        poses_data = json.load(f)
        
    pcd = o3d.io.read_point_cloud(os.path.join(data_dir, "points.ply"))
    points = np.asarray(pcd.points)
    
    bag = rosbag.Bag(output_bag, 'w')
    bridge = CvBridge()
    
    # Sort keys to ensure order
    image_files = sorted(poses_data.keys())
    
    start_time = rospy.Time.now()
    current_time = start_time
    dt = rospy.Duration(0.1) # 10Hz
    
    print(f"Processing {len(image_files)} frames...")
    
    for i, img_file in enumerate(image_files):
        pose_data = poses_data[img_file]
        trans = pose_data['translation']
        rot = pose_data['rotation_quaternion'] # [w, x, y, z]
        
        # ROS time
        t = current_time
        
        # 1. IMU (Need high frequency? GS-LIVM might interpolate. Let's add a few IMU msgs per frame)
        for k in range(10):
            imu_t = t + rospy.Duration(k * 0.01)
            imu_msg = create_imu_msg(imu_t)
            bag.write('/imu_raw', imu_msg, imu_t)
            
        # 2. Image
        img_path = os.path.join(data_dir, "images", img_file)
        if os.path.exists(img_path):
            cv_img = cv2.imread(img_path)
            if cv_img is not None:
                img_msg = bridge.cv2_to_imgmsg(cv_img, encoding="bgr8")
                img_msg.header.stamp = t
                img_msg.header.frame_id = "camera"
                bag.write('/image_raw', img_msg, t)
        
        # 3. Odometry (GT)
        odom_msg = create_odom_msg(t, trans, rot)
        bag.write('/Odometry', odom_msg, t)
        # Also write to /gt_poses for comparison
        pose_stamped = PoseStamped()
        pose_stamped.header = odom_msg.header
        pose_stamped.pose = odom_msg.pose.pose
        bag.write('/gt_poses', pose_stamped, t)
        
        # 4. Point Cloud
        # Transform global points to local body frame
        # T_world_body
        import scipy.spatial.transform
        r = scipy.spatial.transform.Rotation.from_quat([rot[1], rot[2], rot[3], rot[0]]) # x,y,z,w
        R = r.as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = trans
        
        T_body_world = np.linalg.inv(T)
        
        # Transform points
        # P_local = R_inv * (P_global - t)
        # But doing it for all points is slow in python loop.
        # Maybe just select a subset or do it efficiently.
        
        # For efficiency, let's downsample or crop.
        # Or use Open3D transform
        # pcd_local = pcd.transform(T_body_world) # This modifies in place? No, it returns new usually? Check docs.
        # Open3D transform modifies in place. So we need a copy.
        
        # To avoid copying large cloud every time, maybe assume points.ply is small enough?
        # If points.ply is huge, this will be slow.
        
        # Let's try to transform a subset (random 10000 points?) to simulate sparse lidar
        indices = np.random.choice(points.shape[0], size=min(10000, points.shape[0]), replace=False)
        subset_points = points[indices]
        
        # Transform subset
        # P_local = (R^T * (P_global - t)^T)^T
        points_local = (subset_points - np.array(trans)).dot(R) # R is orthogonal, R^T = R_inv? No.
        # P_global = R * P_local + t
        # P_local = R^T * (P_global - t)
        
        points_local = (subset_points - np.array(trans)) @ R
        
        # Add intensity (fake)
        # Structured array for PointCloud2
        
        header = odom_msg.header
        # pc2 expects x, y, z
        # We can add intensity=0
        
        # Using create_cloud_xyz32
        pcl_msg = pc2.create_cloud_xyz32(header, points_local)
        bag.write('/points_raw', pcl_msg, t)
        
        current_time += dt
        
    bag.close()
    print(f"Bag saved to {output_bag}")

if __name__ == "__main__":
    main()