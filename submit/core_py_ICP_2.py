from collections import Counter
from copy import deepcopy
import copy
import glob
import math
# import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rospy
from math import atan2, sin, cos
from visualization_msgs.msg import MarkerArray, Marker
from carla_msgs.msg import CarlaEgoVehicleControl
import sys
from nav_msgs.msg import Odometry, Path
from derived_object_msgs.msg import ObjectArray
import imp
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2 
import os
from pathlib import Path as FilePath

_SUBMIT = FilePath(__file__).resolve().parent
_UTILS = _SUBMIT.parent / "utils"
_FLOW = _UTILS / "ActiveSceneFlow_CARLA" / "SceneFlowEstmation"
_OGC = _UTILS / "OGC"

_POINT_CONFIG = _UTILS / "3DTrans" / "pth" / "pointrcnn_ros.yaml"
_POINT_CHECKPOINT = FilePath(
    os.environ.get("SSF_PAN_POINTRCNN_CHECKPOINT") or _POINT_CONFIG.with_name("pointrcnn_ros_ckpt.pth")
).expanduser()
if not _POINT_CHECKPOINT.is_file():
    raise FileNotFoundError(
        f"Missing PointRCNN weights at {_POINT_CHECKPOINT}. Set SSF_PAN_POINTRCNN_CHECKPOINT."
    )

sys.path.insert(0, str(_UTILS / "ros_numpy" / "src"))
import ros_numpy
import threading
sys.path.append(str(_FLOW))
sys.path.append(str(_OGC))
sys.path.append(str(_UTILS / "RDA_planner"))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
from TFlowV3_Occlussion import TFlow
from models.segnet_carla import MaskFormer3D
import open3d as o3d
import torch
from time import time
from pyquaternion import Quaternion

from scipy.spatial.transform import Rotation as R
import cv2
import tf
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
import tf.transformations as tft


net = TFlow(npoint=4096).cuda()
model_path = str(_FLOW / "model.best.t7")
if not os.path.isfile(model_path):
    raise FileNotFoundError(f"Missing TFlow checkpoint: {model_path}")
net_dict = net.state_dict()
pretrained_dict = torch.load(model_path)

for k, v in pretrained_dict.items():
    if 'module' in k:
        name = k[:]  # remove `module.`
    else:
        name = 'module.' + k[:]  # add `module.`
    net_dict[name] = v

# Setup the segnet network
segnet = MaskFormer3D(n_slot=32,
                        n_point=4096,
                        use_xyz=True,
                        n_transformer_layer=2,
                        transformer_embed_dim=128,
                        transformer_input_pos_enc=False).cuda()

segnet.load_state_dict(torch.load(str(_OGC / "ckpt" / "best.pth.tar"))['model_state'])
segnet.cuda().eval()



# Setup the tracknet network

sys.path.append(str(_UTILS / "OpenPCDet"))
from pcdet.models import build_network, load_data_to_gpu
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.utils import common_utils
class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin'):
        """
        Args:
            root_path:
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.root_path = root_path
        self.ext = ext
        data_file_list = []

        # data_file_list.sort()
        self.sample_file_list = data_file_list

    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        if self.ext == '.bin':
            points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        input_dict = {
            'points': points,
            'frame_id': index,
        }

        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict
cfg_from_yaml_file(str(_POINT_CONFIG), cfg)
logger = common_utils.create_logger()
logger.info('-----------------Quick Demo of 3DTrans-------------------------')
demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False, logger=logger
    )
tracknet = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
tracknet.load_params_from_file(filename=str(_POINT_CHECKPOINT), logger=logger, to_cpu=True)
tracknet.cuda()
tracknet.eval()




##############SLAM Odometry Initialize###############
sys.path.append(str(_UTILS / "PyICP-SLAM"))
from util.ScanContextManager import *
from util.PoseGraphManager import *
from util.UtilsMisc import *
import util.UtilsPointcloud as Ptutils
import util.ICP as ICP




#### Visuliazation
# Borrowed from PointGroup, with order adjusted
COLOR20 = np.array(
    [[245, 130,  48], [  0, 130, 200], [ 60, 180,  75], [255, 225,  25], [145,  30, 180],
     [250, 190, 190], [230, 190, 255], [210, 245,  60], [240,  50, 230], [ 70, 240, 240],
     [  0, 128, 128], [230,  25,  75], [170, 110,  40], [255, 250, 200], [128,   0,   0],
     [170, 255, 195], [128, 128,   0], [255, 215, 180], [  0,   0, 128], [128, 128, 128]])


def build_pointcloud(pc, segm, with_background=False):
    assert pc.shape[1] == 3 and len(pc.shape) == 2, f"Point cloud is of size {pc.shape} and cannot be displayed!"
    if with_background:
        colors = np.concatenate((COLOR20[-1:], COLOR20[:-1]), axis=0)
    else:
        colors = COLOR20

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(pc)
    if segm is not None:
        assert segm.shape[0] == pc.shape[0], f"Point and color id must have same size {segm.shape[0]}, {pc.shape[0]}"
        assert segm.ndim == 1, f"color id must be of size (N,) currently ndim = {segm.ndim}"
        point_cloud.colors = o3d.utility.Vector3dVector(colors[segm % colors.shape[0]] / 255.)
    return point_cloud



class core:


    def __init__(self, planner_file_name='motion_planner.py') -> None:
        self.pc1 = None
        self.pc2 = None
        self.pc1_origin = None
        self.pc2_origin = None
        self.pc1_mask = None
        self.pc2_mask = None
        # self.pc2_time = time()
        # self.pc1_time = self.pc2_time
        self.for_idx = 0
        self.visulization = False
        
        
        #####Visulization#########
        self.pointcloud = o3d.geometry.PointCloud()
        # 创建一个Visualizer对象
        if self.visulization:
            self.vis = o3d.visualization.Visualizer()
            self.vis.create_window()
            opt = self.vis.get_render_option()
            opt.background_color = np.asarray([255, 255, 255])  # 白色背景


        #####Odmerty##
        self.icp_initial = np.eye(4)
        num_frames = 10000
        # Pose Graph Manager (for back-end optimization) initialization
        self.PGM = PoseGraphManager()
        self.PGM.addPriorFactor()
        # Result saver
        save_dir = "result/" + '00'
        if not os.path.exists(save_dir): os.makedirs(save_dir)
        self.ResultSaver = PoseGraphResultSaver(init_pose=self.PGM.curr_se3, 
                                    save_gap=300,
                                    num_frames=10000,
                                    seq_idx='00',
                                    save_dir=save_dir)
        # Scan Context Manager (for loop detection) initialization
        num_rings = 20
        num_sectors = 60
        num_candidates = 30
        self.loop_threshold = 0.50
        self.SCM = ScanContextManager(shape=[num_rings, num_sectors], 
                                                num_candidates=num_candidates, 
                                                threshold=self.loop_threshold)
        # for save the results as a video
        self.fig_idx = 1
        self.fig = plt.figure(self.fig_idx)
        num_frames_to_skip_to_show = 5
        self.num_frames_to_save = np.floor(num_frames/num_frames_to_skip_to_show)
        self.num_icp_points = 4096
        self.try_gap_loop_detection = 10




        rospy.init_node('run', anonymous=True)
        self.listener = tf.TransformListener()


        # information
        # print(sys.path)
        txt_path = str(_SUBMIT / "ref_path_Town03.txt")
        point_array = np.loadtxt(txt_path)
        self.ref_path_list = [ np.c_[point] for point in point_array] # reference path for vehicle

        self.robot_state = self.ref_path_list[0].copy()  # robot state: x, y, theta (yaw)
        self.shape = [4.69, 1.85, 2.87, 1.75]  # length, width, wheelbase, width_wheelbase; All the objects are with this shape
        self.obstacle_list = []  # list of obstacles states, each obstacle is a (3, 1) matrix (x, y, theta); The shape of the obstacle is same with the robot (self.shape)
        # Plot Message in rviz
        self.marker_array_car = MarkerArray()  # plot car marker
        self.marker_array_obs = MarkerArray()  # plot obstacle marker
        self.marker_array_path = MarkerArray() # plot path marker 

        self.path_line = self.generate_path(self.ref_path_list)

        self.output_control = CarlaEgoVehicleControl()

        abs_path = str(_SUBMIT / "answers" / planner_file_name)
        planner_class = imp.load_source('planner_class', abs_path)
        self.mp = planner_class.motion_planner(self.shape, self.ref_path_list)


        # subscribe
        rospy.Subscriber("/carla/ego_vehicle/odometry", Odometry, self.odometry_callback)    
        # rospy.loginfo("Subscribed to /carla/ego_vehicle/odometry")
        # rospy.Subscriber("/carla/ego_vehicle/objects", ObjectArray, self.obstacle_callback) 
        rospy.Subscriber("/carla/ego_vehicle/lidar", PointCloud2, self.pc_callback) 

        # publish
        self.pub_marker_car = rospy.Publisher('/carla/ego_vehicle/car_marker', MarkerArray, queue_size=1)
        self.pub_vel = rospy.Publisher('/carla/ego_vehicle/vehicle_control_cmd', CarlaEgoVehicleControl, queue_size=1) 
        # self.pub_current_path = rospy.Publisher('/carla/ego_vehicle/current_path', Path, queue_size=10)
        self.pub_marker_obs = rospy.Publisher('/carla/ego_vehicle/obs_marker', MarkerArray, queue_size=1)
        self.pub_path = rospy.Publisher('reference_path', Path, queue_size=1)

    def publisher(self):
        
        rate = rospy.Rate(50) # 10hz

        while rospy.is_shutdown() is False:
            if self.pc1_origin is not None and self.pc2_origin is not None:
                vel  = self.mp.calculate_velocity(self.robot_state, self.obstacle_list)

                self.output_control.throttle = abs(vel[0, 0])
                self.output_control.steer = vel[1, 0]

                if  vel[0, 0]  <  0:
                    self.output_control.reverse = True
                else :
                    self.output_control.reverse = False

                if abs(self.output_control.throttle) <= 0.05:
                    self.output_control.brake = 1.0
                else:
                    self.output_control.brake = 0.0

                # publish topic
                self.pub_marker_car.publish(self.marker_array_car)
                # rospy.loginfo(self.obstacle_list)
                self.pub_marker_obs.publish(self.marker_array_obs)
                self.pub_path.publish(self.path_line)
                self.pub_vel.publish(self.output_control)

                rospy.loginfo_once("Publish car marker sueccessfully")
                rospy.loginfo_throttle(2, "Publish Velocity {} sueccessfully".format(vel))
                rate.sleep()
                
                self.ResultSaver.vizCurrentTrajectory(fig_idx=self.fig_idx)  
            # 更新Visualizer
            if self.visulization:
                    # print(self.pc1_origin)
                    try:
                        self.pcd = build_pointcloud(np.array(self.pc1_origin), np.array(self.pc1_mask), with_background=True).translate([200, 0.0, 0.0])
                        self.vis.clear_geometries()
                        self.vis.add_geometry(self.pcd)
                        self.vis.poll_events()
                        self.vis.update_renderer()
                    except:
                       continue

    
    def odometry_callback(self, data):
        # rospy.loginfo("Received odometry message")
        
        self.marker_array_car = MarkerArray()

        x = data.pose.pose.position.x
        y = data.pose.pose.position.y
        z = data.pose.pose.position.z

        quat = data.pose.pose.orientation


        raw = core.quat_to_yaw(quat)

        offset = self.shape[2] / 2
            
        self.robot_state[0] = x - offset * cos(raw)
        self.robot_state[1] = y - offset * sin(raw)
        self.robot_state[2] = raw


        # 12032881
        # odom_state = np.array([[x], [y], [raw]])
        # try:
        #     (trans,rot) = self.listener.lookupTransform('/map', '/ego_vehicle', rospy.Time(0))
        # except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
        #     rospy.loginfo_throttle(1, 'waiting for tf for the tranform from odom to map') 
        # raw = core.quat_to_yaw_list(rot)
        # rot_matrix = np.array([[np.cos(raw), -np.sin(raw)], [np.sin(raw), np.cos(raw)]])
        # trans_matrix = np.array([[trans[0]], [trans[1]]])

        # map_state = np.zeros((3, 1)) 
        # map_state[0:2] = rot_matrix @ odom_state[0:2] + trans_matrix
        # map_state[2, 0] = odom_state[2, 0] + raw
        # self.robot_state = map_state




        marker = Marker()

        marker.header.frame_id = 'map'
        marker.header.seq = 0
        marker.header.stamp = rospy.get_rostime()

        marker.id = 100
        marker.type = 1

        marker.scale.x = 4.7
        marker.scale.y = 1.9
        marker.scale.z = 1.6
        marker.color.a = 1.0
        marker.color.r = 255/255
        marker.color.g = 0/255
        marker.color.b = 255/255

        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = z
        marker.pose.orientation = quat

        self.marker_array_car.markers.append(marker)


    def obstacle_callback(self, data):
        # rospy.loginfo("Received obstacle message")
        self.marker_array_obs = MarkerArray()

        self.obstacle_list = []

        for i, object_data in enumerate(data.objects):

            pose_x = object_data.pose.position.x
            pose_y = object_data.pose.position.y
            pose_z = object_data.pose.position.z

            quat = object_data.pose.orientation
            yaw = core.quat_to_yaw(quat)

            self.obstacle_list.append(np.array([pose_x, pose_y, yaw]).reshape(3, 1))

            marker = Marker()
            marker.header.frame_id = 'map'
            marker.header.seq = 0
            marker.header.stamp = rospy.get_rostime()

            marker.scale.x = 4.7
            marker.scale.y = 1.8
            marker.scale.z = 1.4
            marker.color.a = 1.0
            marker.color.r = 30/255
            marker.color.g = 144/255
            marker.color.b = 255/255

            # marker.id = self.marker_id + 1
            # self.marker_id = self.marker_id + 1
            marker.id = i + 1
            marker.type = 1
            marker.pose.position.x = pose_x
            marker.pose.position.y = pose_y
            marker.pose.position.z = pose_z + marker.scale.z/2
            marker.pose.orientation = quat

            self.marker_array_obs.markers.append(marker)

    def slove_RT_by_SVD(self, A, B):
        '''
        Calculates the least-squares best-fit transform that maps corresponding points A to B in m spatial dimensions
        Input:
        A: Nxm numpy array of corresponding points
        B: Nxm numpy array of corresponding points
        Returns:
        T: (m+1)x(m+1) homogeneous transformation matrix that maps A on to B
        R: mxm rotation matrix
        t: mx1 translation vector
        '''

        assert A.shape == B.shape

        # get number of dimensions
        m = A.shape[1]

        # translate points to their centroids
        centroid_A = np.mean(A, axis=0)
        centroid_B = np.mean(B, axis=0)
        AA = A - centroid_A
        BB = B - centroid_B

        # rotation matrix
        H = np.dot(AA.T, BB)
        U, S, Vt = np.linalg.svd(H)
        R = np.dot(Vt.T, U.T)

        # special reflection case
        if np.linalg.det(R) < 0:
            Vt[m-1,:] *= -1
            R = np.dot(Vt.T, U.T)

        # translation
        t = centroid_B.T - np.dot(R,centroid_A.T)
        return R,t
    # 更新点云的回调函数
    def update_point_cloud(self, vis):
        self.pcd.points = o3d.utility.Vector3dVector(np.random.rand(1000, 3))
        vis.update_geometry(self.pcd)
        return True
    def pc_callback(self, data): 
        self.obstacle_list = []
        self.marker_array_obs = MarkerArray()
        # self.pc1_time = self.pc2_time
        # self.pc2_time = time()
        # t = self.pc2_time - self.pc1_time
        pc = ros_numpy.numpify(data)
        
        pc = ros_numpy.point_cloud2.get_xyz_seg_points(pc, remove_nans=False, dtype=float, nb_points=4096)
    
        if pc is not None:
            mask = pc[:,3]
            pc = pc[:,:3]
            self.pc1_origin = self.pc2_origin
            self.pc2_origin = pc
            pc = torch.tensor(pc).unsqueeze(0).contiguous().cuda().float().transpose(2, 1).contiguous()

            self.pc1 = self.pc2
            self.pc1_mask = self.pc2_mask
            self.pc2 = pc
            self.pc2_mask = mask


            # 12032881
            try:
                (trans,rot) = self.listener.lookupTransform('/map','/ego_vehicle',   rospy.Time(0))
            except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
                rospy.loginfo_throttle(1, 'waiting for tf for the tranform from lidar to map') 
            raw = core.quat_to_yaw_list(rot)
            rot_matrix = np.array([[np.cos(raw), -np.sin(raw)], [np.sin(raw), np.cos(raw)]])
            trans_matrix = np.array([[trans[0]], [trans[1]]])
            # trans_matrix = np.reshape(trans_matrix, (2, 1))
#################################################################################
            if self.pc1 is not None:
                with torch.no_grad():


                    flow_pred, fps_pc1_idxs = net(self.pc1, self.pc2)
                    pred_flow_sum = flow_pred[0]
                    np_flow = pred_flow_sum.permute(0, 2, 1).contiguous().cpu().detach().squeeze(0).numpy()


                    # move_gt_addPC = np.concatenate((self.pc1_origin,np_flow), axis=1)
                    # modelG = GaussianMixture(n_components=2)
                    # # model = KMeans(n_clusters=2)
                    # # 调用 fit 方法对数据进行聚类，先用高斯模糊算法，感觉效果比较好
                    # self.pc1_mask = modelG.fit_predict(move_gt_addPC)  # 这个是所有分类
                    # fg_label = Counter(self.pc1_mask).most_common(1)[0][0]  # 调用Counter函数找出出现最多的label作为背景label
                    # fg_label_index = np.argwhere(self.pc1_mask == fg_label).flatten()  # 找出背景label所在的索引
                    # self.pc1_origin = self.pc1_origin[fg_label_index]
                    # # self.pc1_mask = self.pc1_mask[fg_label_index]

                    # self.pointcloud.points = o3d.utility.Vector3dVector(self.pc1_origin)
                    # self.pc1_mask = self.pointcloud.cluster_dbscan(eps=2.0, min_points=10)



                    # pcs = self.pc1.permute(0, 2, 1).contiguous().cuda()
                    # self.pc1_mask = segnet(pcs, pcs).squeeze(0).cpu().numpy().argmax(1)
                    # fg_label_index = np.argwhere(self.pc1_mask != 21).flatten()      
                    # pc1_origin = self.pc1_origin[fg_label_index]
                    # pc1_mask = self.pc1_mask[fg_label_index]


                    input_dict = {
                        'points': self.pc1_origin,
                        'frame_id': 1,
                    }
                    data_dict = demo_dataset.prepare_data(data_dict=input_dict)
                    data_dict = demo_dataset.collate_batch([data_dict])
                    load_data_to_gpu(data_dict)
                    pred_dicts, _ = tracknet.forward(data_dict)
                    pred_boxes = pred_dicts[0]['pred_boxes'].cpu()

            


                # pcds = []
                # pcds.append(build_pointcloud(np.array(self.pc1_origin), np.array(self.pc1_mask), with_background=True).translate([200, 0.0, 0.0]))
                # o3d.visualization.draw_geometries(pcds)
#########################################################################################
                # pc1 = pc1_origin
                # for i, m in enumerate(np.unique(pc1_mask)):
                #     if m != -1:
                #         m_idx = np.where(pc1_mask == m)
                        
                #         m_xyz = pc1[m_idx]
                #         m_xy = m_xyz[:,:2]
                        
                #         global_m_xy = trans_matrix + rot_matrix @ (m_xy.T)
                #         # print(global_m_xy.shape)
                #         global_rect = cv2.minAreaRect((global_m_xy.T).astype(np.float32))
                #         global_box = cv2.boxPoints(global_rect)
                #         area = cv2.contourArea(global_box)
                #         x, y, w, h, theta = global_rect[0][0], global_rect[0][1], global_rect[1][0], global_rect[1][1], global_rect[2]
                #         if area < 10:
                #             global_vertices = global_box.T
                            
                #             # np_flow = (trans_matrix + rot_matrix @ (np_flow[:,:2].T)).T
                #             # m_xy_vel = (np_flow[m_idx].mean(axis = 0) / 0.02)                
                                        
                #             m_xy_vel  = [0, 0]
                #             self.obstacle_list.append(self.mp.get_obs_tuple(x, y, theta, w+0.5, h+0.5, m_xy_vel))
                            
        
                #             #####Visulization#########
                #             z = m_xyz [:,2].mean()
                #             marker = Marker()
                #             marker.header.frame_id = 'map'
                #             marker.header.seq = 0
                #             marker.header.stamp = rospy.get_rostime()

                #             marker.scale.x = w
                #             marker.scale.y = h
                #             marker.scale.z = 1.4
                #             marker.color.a = 1.0
                #             marker.color.r = 30/255
                #             marker.color.g = 144/255
                #             marker.color.b = 255/255
                #             marker.id = i + 1
                #             marker.type = 1
                #             marker.pose.position.x = x
                #             marker.pose.position.y = y
                #             marker.pose.position.z = z + marker.scale.z/2
                #             marker.pose.orientation = self.mp.yaw_to_quat(theta/180)

                #             self.marker_array_obs.markers.append(marker)
# #################################################################################

#########################################################################################
                for i, m in enumerate(pred_boxes):
                    x, y, z, w, h, l, theta = m[0], m[1], m[2], m[3], m[4], m[5], m[6]
                    m_xy = np.array([[x,y]])
                    x, y = trans_matrix + rot_matrix @ (m_xy.T)
                    theta = theta + raw
                    m_xy_vel  = [0, 0]
                    self.obstacle_list.append(self.mp.get_obs_tuple(x, y, theta, w+0.5, h+0.5, m_xy_vel))
                            
        
                    #####Visulization#########
                    marker = Marker()
                    marker.header.frame_id = 'map'
                    marker.header.seq = 0
                    marker.header.stamp = rospy.get_rostime()

                    marker.scale.x = w
                    marker.scale.y = h
                    marker.scale.z = l
                    marker.color.a = 1.0
                    marker.color.r = 30/255
                    marker.color.g = 144/255
                    marker.color.b = 255/255

                    # marker.id = self.marker_id + 1
                    # self.marker_id = self.marker_id + 1
                    marker.id = i + 1
                    marker.type = 1
                    marker.pose.position.x = x
                    marker.pose.position.y = y
                    marker.pose.position.z = z + marker.scale.z/2
                    marker.pose.orientation = self.mp.yaw_to_quat(theta)

                    self.marker_array_obs.markers.append(marker)
                    # self.obstacle_list = []
# #################################################################################
###########Odometry######################
                # save current node
                prev_scan_pts = self.pc1_origin
                curr_scan_pts = self.pc2_origin 
                self.PGM.curr_node_idx = self.for_idx # make start with 0
                self.for_idx += 1
                self.SCM.addNode(node_idx=self.PGM.curr_node_idx, ptcloud=curr_scan_pts)
                if(self.PGM.curr_node_idx == 0):
                    self.PGM.prev_node_idx = self.PGM.curr_node_idx
                    prev_scan_pts = copy.deepcopy(curr_scan_pts)
                    self.icp_initial = np.eye(4)
                else:

                    ############open3d####################
                    # source = o3d.geometry.PointCloud()
                    # source.points = o3d.utility.Vector3dVector(curr_scan_pts)

                    # target = o3d.geometry.PointCloud()
                    # target.points = o3d.utility.Vector3dVector(prev_scan_pts)

                    # reg_p2p = o3d.pipelines.registration.registration_icp(
                    #                                                     source = source, 
                    #                                                     target = target, 
                    #                                                     max_correspondence_distance = 10, 
                    #                                                     init = self.icp_initial, 
                    #                                                     estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPoint(), criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20)
                    #                                                     )
                    # odom_transform = reg_p2p.transformation 
                    
                    ############ICP####################
                    odom_transform, _, _ = ICP.icp(curr_scan_pts, prev_scan_pts, init_pose=self.icp_initial, max_iterations=20)


                    ############SSF Odometry####################                   
                    # source = self.pc1_origin
                    # target = source + np_flow
                    # R, t = self.slove_RT_by_SVD(target, source)
                    
                    # odom_transform = np.eye(4)
                    
                    # odom_transform = core.compute_transformation_matrix(trans,rot)
                    
                    
                    
                    # update the current (moved) pose 
                    self.PGM.curr_se3 = np.matmul(self.PGM.curr_se3, odom_transform)
                    self.icp_initial = odom_transform # assumption: constant velocity model (for better next ICP converges)

                    # add the odometry factor to the graph 
                    self.PGM.addOdometryFactor(odom_transform)

                    # renewal the prev information 
                    self.PGM.prev_node_idx = self.PGM.curr_node_idx
                    # prev_scan_pts = copy.deepcopy(curr_scan_pts)
                    # loop detection and optimize the graph 
                    if(self.PGM.curr_node_idx > 1 and self.PGM.curr_node_idx % self.try_gap_loop_detection == 0): 
                        
                        # 1/ loop detection 
                        loop_idx, loop_dist, yaw_diff_deg = self.SCM.detectLoop()
                        if(loop_idx == None): # NOT FOUND
                            pass
                        else:
                            print("Loop event detected: ", self.PGM.curr_node_idx, loop_idx, loop_dist)
                            # 2-1/ add the loop factor 
                            loop_scan_down_pts = self.SCM.getPtcloud(loop_idx)
                            loop_transform, _, _ = ICP.icp(curr_scan_pts, loop_scan_down_pts, init_pose=yawdeg2se3(yaw_diff_deg), max_iterations=20)
                            self.PGM.addLoopFactor(loop_transform, loop_idx)

                            # 2-2/ graph optimization 
                            self.PGM.optimizePoseGraph()

                            # 2-2/ save optimized poses
                            self.ResultSaver.saveOptimizedPoseGraphResult(self.PGM.curr_node_idx, self.PGM.graph_optimized)
                        # save the ICP odometry pose result (no loop closure)
                        self.ResultSaver.saveUnoptimizedPoseGraphResult(self.PGM.curr_se3, self.PGM.curr_node_idx)   


    @staticmethod
    def generate_path(ref_path_list):
        path = Path()

        path.header.seq = 0
        path.header.stamp = rospy.get_rostime()
        path.header.frame_id = 'map'

        for i in range(len(ref_path_list)):
            ps = PoseStamped()
            ps.pose.position.x = ref_path_list[i][0, 0]
            ps.pose.position.y = ref_path_list[i][1, 0]
            ps.pose.position.z = 0

            path.poses.append(ps)

        return path


    @staticmethod
    def quat_to_yaw(quater):
        
        w = quater.w
        x = quater.x
        y = quater.y
        z = quater.z

        raw = atan2(2* ( w*z + x *y), 1 - 2 * (pow(z, 2) + pow(y, 2)))

        return raw
    
    @staticmethod
    def quat_to_yaw_list(quater):
         
        x = quater[0]
        y = quater[1]
        z = quater[2]
        w = quater[3]

        raw = atan2(2* ( w*z + x *y), 1 - 2 * (pow(z, 2) + pow(y, 2)))

        return raw
    
    @staticmethod

    def compute_transformation_matrix(trans, rot):
        # Convert quaternion to rotation matrix using tf.transformations
        T = tft.quaternion_matrix(rot)
        
        # Assign the translation vector to the transformation matrix
        T[0:3, 3] = trans
        
        return T




    


   
  
