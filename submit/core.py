"""CARLA controller for the SSF-PAN simulation."""

import importlib.util
import math
from math import atan2, cos, sin
import os
import sys
from time import time

if __package__:
    from .ssfpan_config import ControllerConfig, DEFAULT_PLANNER, NEUPAN, OGC, RDA, ROS_NUMPY
else:
    from ssfpan_config import ControllerConfig, DEFAULT_PLANNER, NEUPAN, OGC, RDA, ROS_NUMPY

# This checkout includes a ros_numpy extension for CARLA semantic lidar.
sys.path[:0] = [str(ROS_NUMPY), str(OGC), str(OGC / "models")]
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:32")

import cv2
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import open3d as o3d
import ros_numpy
import rospy
import sensor_msgs.point_cloud2 as pc2
import tf
import torch
from carla_msgs.msg import CarlaEgoVehicleControl
from cv_bridge import CvBridge
from derived_object_msgs.msg import ObjectArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Image, PointCloud2, PointField
from visualization_msgs.msg import MarkerArray, Marker


def load_segmentation(checkpoint):
    from segnet_carla import MaskFormer3D

    model = MaskFormer3D(
        n_slot=32,
        n_point=4096,
        use_xyz=True,
        n_transformer_layer=2,
        transformer_embed_dim=128,
        transformer_input_pos_enc=False,
    ).cuda()
    model.load_state_dict(torch.load(str(checkpoint))["model_state"])
    return model.cuda().eval()


def load_planner(path):
    """Load a trusted challenge planner, as in the original submission."""
    spec = importlib.util.spec_from_file_location("planner_class", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[spec.name]
        raise
    return module.motion_planner

# Optional TFlow experiment (inactive in the default controller).
# from ssfpan_config import UTILS
# sys.path.append(str(UTILS / "ActiveSceneFlow_CARLA/SceneFlowEstmation"))
# from TFlowV3_Occlussion import TFlow
# from collections import Counter
# from sklearn.mixture import GaussianMixture
# net = TFlow(npoint=8192).cuda().eval()
# model_path = UTILS / "ActiveSceneFlow_CARLA/SceneFlowEstmation/model.best.t7"
# if not os.path.exists(model_path):
#     print("can't find pretrained model")
#     exit()
# net_dict = net.state_dict()
# pretrained_dict = torch.load(model_path)

# for k, v in pretrained_dict.items():
#     if 'module' in k:
#         name = k[:]  # remove `module.`
#     else:
#         name = 'module.' + k[:]  # add `module.`
#     net_dict[name] = v

# Optional tracking experiment (inactive in the default controller).
# from ssfpan_config import UTILS
# sys.path.append(str(UTILS / "OpenPCDet"))
# from pcdet.models import build_network, load_data_to_gpu
# from pcdet.config import cfg, cfg_from_yaml_file
# from pcdet.datasets import DatasetTemplate
# from pcdet.utils import common_utils
# class DemoDataset(DatasetTemplate):
#     def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin'):
#         """
#         Args:
#             root_path:
#             dataset_cfg:
#             class_names:
#             training:
#             logger:
#         """
#         super().__init__(
#             dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
#         )
#         self.root_path = root_path
#         self.ext = ext
#         data_file_list = []

#         # data_file_list.sort()
#         self.sample_file_list = data_file_list

#     def __len__(self):
#         return len(self.sample_file_list)

#     def __getitem__(self, index):
#         if self.ext == '.bin':
#             points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
#         elif self.ext == '.npy':
#             points = np.load(self.sample_file_list[index])
#         else:
#             raise NotImplementedError

#         input_dict = {
#             'points': points,
#             'frame_id': index,
#         }

#         data_dict = self.prepare_data(data_dict=input_dict)
#         return data_dict
# cfg_from_yaml_file(str(UTILS / "3DTrans/pth/pointrcnn_ros.yaml"), cfg)
# logger = common_utils.create_logger()
# logger.info('-----------------Quick Demo of 3DTrans-------------------------')
# demo_dataset = DemoDataset(
#         dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False, logger=logger
#     )
# tracknet = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
# tracknet.load_params_from_file(filename=str(UTILS / "3DTrans/pth/pointrcnn_ros_ckpt.pth"), logger=logger, to_cpu=True)
# tracknet.cuda()
# tracknet.eval()

# Visualization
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


def load_waypoints(txt_path):
    points = np.loadtxt(txt_path, ndmin=2)
    while len(points) < 4:
        points = np.vstack([points, points[-1]])
    return [point.reshape(3, 1) for point in points]


class core:
    def __init__(self, planner_file_name=DEFAULT_PLANNER, *, config=None) -> None:
        config = config or ControllerConfig(planner=planner_file_name)
        self.segnet = load_segmentation(config.seg_checkpoint)
        self.pc1 = None
        self.pc2 = None
        self.pc1_origin = None
        self.pc1_fg = PointCloud2()
        self.pc1_bg = PointCloud2()
        self.pc2_origin = None
        self.pc1_mask = None
        self.pc2_mask = None
        self.pc2_time = time()
        self.pc1_time = self.pc2_time
        self.visualization = config.viewer
        self.global_pc1_fg = None
        self.use_NeuPAN = config.controller == "neupan"
        if self.use_NeuPAN:
            sys.path.insert(0, str(NEUPAN))
            from neupan import neupan

            self.neupan_planner = neupan.init_from_yaml(
                str(config.neupan_config), pan=config.pan_options()
            )
            self.txt_path_NeuPAN = str(config.neupan_route)
            self.waypoints = load_waypoints(self.txt_path_NeuPAN)
            self.neupan_planner.update_initial_path_from_waypoints(self.waypoints)
        self.scaling = 10
        self.steer = 0
        self.pointcloud = o3d.geometry.PointCloud()
        if self.visualization:
            self.vis = o3d.visualization.Visualizer()
            if not self.vis.create_window():
                raise RuntimeError("Unable to open the Open3D window. Try --no-viewer.")
            opt = self.vis.get_render_option()
            opt.background_color = np.asarray([255, 255, 255])

        rospy.init_node("run", anonymous=True)
        self.listener = tf.TransformListener()

        point_array = np.loadtxt(config.route, ndmin=2)
        self.ref_path_list = [np.c_[point] for point in point_array]

        self.robot_state = self.ref_path_list[0].copy()  # robot state: x, y, theta (yaw)
        self.shape = [4.69, 1.85, 2.87, 1.75]  # length, width, wheelbase, track width
        self.obstacle_list = []  # Each obstacle stores x, y and yaw as a column vector.
        # RViz markers
        self.marker_array_car = MarkerArray()  # plot car marker
        self.marker_array_obs = MarkerArray()  # plot obstacle marker
        self.marker_array_path = MarkerArray() # plot path marker

        self.path_line = self.generate_path(self.ref_path_list)

        self.output_control = CarlaEgoVehicleControl()

        if not self.use_NeuPAN:
            if config.planner == "motion_planner.py":
                sys.path.insert(0, str(RDA))
            planner_class = load_planner(config.planner_path)
            self.mp = planner_class(self.shape, self.ref_path_list)

        # ROS subscriptions
        rospy.Subscriber("/carla/ego_vehicle/odometry", Odometry, self.odometry_callback)

        rospy.Subscriber("/carla/ego_vehicle/objects", ObjectArray, self.obstacle_callback)
        rospy.Subscriber("/carla/ego_vehicle/lidar", PointCloud2, self.pc_callback)

        # ROS publishers
        self.pub_marker_car = rospy.Publisher('/carla/ego_vehicle/car_marker', MarkerArray, queue_size=1)
        self.pub_vel = rospy.Publisher('/carla/ego_vehicle/vehicle_control_cmd', CarlaEgoVehicleControl, queue_size=1)

        self.pub_marker_obs = rospy.Publisher('/carla/ego_vehicle/obs_marker', MarkerArray, queue_size=1)
        self.pub_path = rospy.Publisher('reference_path', Path, queue_size=1)

        self.pub_bg_velodyne_points = rospy.Publisher('/carla/ego_vehicle/bg_velodyne_points', PointCloud2, queue_size=100)
        self.pub_fg_velodyne_points = rospy.Publisher('/carla/ego_vehicle/fg_velodyne_points', PointCloud2, queue_size=100)
        self.pub_image = rospy.Publisher('/carla/ego_vehicle/point_cloud_image', Image, queue_size=1)
        self.image_msg = None
        self.bridge = CvBridge()

    def publisher(self):
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            if self.use_NeuPAN:
                # Reuse the full N x 3 scan until the next lidar callback.
                points = self.global_pc1_fg
                if points is not None:
                    points = points[:, :2].T
                vel, info = self.neupan_planner(self.robot_state, points)
                if info["arrive"]:
                    throttle = 0
                    self.steer = 0
                else:
                    throttle = round(vel[0, 0], 2) / self.scaling
                    steer = -round(vel[1, 0], 2)
                    # 一阶低通滤波
                    alpha = 0.95
                    self.steer = alpha * steer + (1 - alpha) * self.steer
                vel = np.array([[throttle], [self.steer]])
            else:
                vel = self.mp.calculate_velocity(self.robot_state, self.obstacle_list)

            self.output_control.throttle = abs(vel[0, 0])
            self.output_control.steer = vel[1, 0]

            self.output_control.reverse = bool(vel[0, 0] < 0)

            if abs(self.output_control.throttle) <= 0.05:
                self.output_control.brake = 1.0
            else:
                self.output_control.brake = 0.0

            # publish topic
            self.pub_marker_car.publish(self.marker_array_car)

            self.pub_marker_obs.publish(self.marker_array_obs)
            self.marker_array_obs = MarkerArray()
            self.pub_path.publish(self.path_line)
            self.pub_vel.publish(self.output_control)
            self.pub_bg_velodyne_points.publish(self.pc1_bg)
            self.pub_fg_velodyne_points.publish(self.pc1_fg)
            if self.image_msg is not None:
                self.pub_image.publish(self.image_msg)

            rospy.loginfo_once("Publishing car markers")
            rospy.loginfo_throttle(2, "Published velocity {}".format(vel))
            rate.sleep()

            # 更新Visualizer
            if self.visualization and self.pc1_origin is not None:
                try:
                    self.pcd = build_pointcloud(
                        np.array(self.pc1_origin), np.array(self.pc1_mask), with_background=True
                    ).translate([200, 0.0, 0.0])
                    self.vis.clear_geometries()
                    self.vis.add_geometry(self.pcd)
                    self.vis.poll_events()
                    self.vis.update_renderer()
                except (AssertionError, RuntimeError, ValueError) as exc:
                    rospy.logwarn_throttle(2, f"Open3D viewer: {exc}")

    def odometry_callback(self, data):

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

        self.marker_array_obs = MarkerArray()

        self.obstacle_list = []

        for i, object_data in enumerate(data.objects):

            pose_x = object_data.pose.position.x
            pose_y = object_data.pose.position.y
            pose_z = object_data.pose.position.z

            quat = object_data.pose.orientation
            yaw = core.quat_to_yaw(quat)
            if self.calculate_distance((self.robot_state[0],self.robot_state[1]),(pose_x,pose_y)) < 50:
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
        return R, t

    def update_point_cloud(self, vis):
        self.pcd.points = o3d.utility.Vector3dVector(np.random.rand(1000, 3))
        vis.update_geometry(self.pcd)
        return True

    def pc_callback(self, data):
        self.obstacle_list = []
        self.marker_array_obs = MarkerArray()
        self.pc1_time = self.pc2_time
        self.pc2_time = time()
        pc = ros_numpy.numpify(data)

        pc = ros_numpy.point_cloud2.get_xyz_seg_points(pc, remove_nans=False, dtype=float, nb_points=4096)

        if pc is not None:
            mask = pc[:,3]
            pc = pc[:,:3]
            self.pc1_origin = self.pc2_origin
            self.pc2_origin = pc
            pc = torch.tensor(pc).unsqueeze(0).contiguous().float().transpose(2, 1).contiguous()

            self.pc1 = self.pc2
            self.pc1_mask = self.pc2_mask
            self.pc2 = pc
            self.pc2_mask = mask

            try:
                trans, rot = self.listener.lookupTransform("/map", "/ego_vehicle", rospy.Time(0))
            except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
                rospy.loginfo_throttle(1, "Waiting for the lidar-to-map transform")
                return
            # 将四元数转换为旋转矩阵
            R = tf.transformations.quaternion_matrix(rot)[:3, :3]

            # 平移向量
            t = np.array(trans).reshape(3, 1)
            raw = core.quat_to_yaw_list(rot)
            rot_matrix = np.array([[np.cos(raw), -np.sin(raw)], [np.sin(raw), np.cos(raw)]])
            trans_matrix = np.array([[trans[0]], [trans[1]]])
            # trans_matrix = np.reshape(trans_matrix, (2, 1))

            if self.pc1 is not None:
                with torch.no_grad():

                    # start_time = time()
                    # flow_pred, fps_pc1_idxs = net(self.pc1.cuda(), self.pc2.cuda())
                    # pred_flow_sum = flow_pred[0]
                    # np_flow = pred_flow_sum.permute(0, 2, 1).contiguous().cpu().detach().squeeze(0).numpy()
                    # end_time = time()

                    # inference_time = end_time - start_time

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

                    pcs = self.pc1.permute(0, 2, 1).contiguous().cuda()
                    start_time = time()
                    self.pc1_mask = self.segnet(pcs, pcs).squeeze(0).cpu().numpy().argmax(1)
                    end_time = time()

                    inference_time = end_time - start_time
                    rospy.logdebug("OGC inference time: %.4f s", inference_time)
                    bg_label_index = np.argwhere(self.pc1_mask == 21).flatten()
                    fg_label_index = np.argwhere(self.pc1_mask != 21).flatten()
                    pc1_fg = self.pc1_origin[fg_label_index]
                    pc1_fg_mask = self.pc1_mask[fg_label_index]
                    # bg_label_index = np.random.choice(self.pc1_origin.shape[0], 8192, replace=False)
                    pc1_bg = self.pc1_origin[bg_label_index]

                    global_pc1_fg = ( t+ R @ (pc1_fg.T)).T
                    self.global_pc1_fg = global_pc1_fg
                    # self.global_pc1_fg = pc1_fg.T
                    global_pc1_bg = (t+ R @ (pc1_bg.T)).T
                    # global_pc1_bg = pc1_bg

                    # input_dict = {
                    #     'points': self.pc1_origin,
                    #     'frame_id': 1,
                    # }
                    # data_dict = demo_dataset.prepare_data(data_dict=input_dict)
                    # data_dict = demo_dataset.collate_batch([data_dict])
                    # load_data_to_gpu(data_dict)
                    # pred_dicts, _ = tracknet.forward(data_dict)
                    # pred_boxes = pred_dicts[0]['pred_boxes'].cpu()

                # pcds = []
                # pcds.append(build_pointcloud(np.array(self.pc1_origin), np.array(self.pc1_mask), with_background=True).translate([200, 0.0, 0.0]))
                # o3d.visualization.draw_geometries(pcds)
                self.pcd = build_pointcloud(np.array(self.pc1_origin), np.array(self.pc1_mask), with_background=True).translate([200, 0.0, 0.0])
                pc_image = self.convert_point_cloud_to_image(self.pcd)
                self.image_msg = self.bridge.cv2_to_imgmsg(pc_image, encoding="bgr8")

                pc1 = pc1_fg
                for i, m in enumerate(np.unique(pc1_fg_mask)):
                    if m != -1:
                        m_idx = np.where(pc1_fg_mask == m)

                        m_xyz = pc1[m_idx]
                        m_xy = m_xyz[:,:2]

                        global_m_xy = trans_matrix + rot_matrix @ (m_xy.T)

                        global_rect = cv2.minAreaRect((global_m_xy.T).astype(np.float32))
                        global_box = cv2.boxPoints(global_rect)
                        area = cv2.contourArea(global_box)
                        x, y, w, h, theta = global_rect[0][0], global_rect[0][1], global_rect[1][0], global_rect[1][1], global_rect[2]
                        if area < 10:
                            global_vertices = global_box.T

                            # np_flow = (trans_matrix + rot_matrix @ (np_flow[:,:2].T)).T
                            # m_xy_vel = (np_flow[m_idx].mean(axis = 0) / 0.02)

                            m_xy_vel  = [0, 0]

                            # self.obstacle_list.append(self.mp.get_obs_tuple(x, y, theta, w+0.5, h+0.5, m_xy_vel))
                            # Optional RViz markers.
                            # z = m_xyz [:,2].mean()
                            # marker = Marker()
                            # marker.header.frame_id = 'map'
                            # marker.header.seq = 0
                            # marker.header.stamp = rospy.get_rostime()

                            # marker.scale.x = w
                            # marker.scale.y = h
                            # marker.scale.z = 1.4
                            # marker.color.a = 1.0
                            # marker.color.r = 30/255
                            # marker.color.g = 144/255
                            # marker.color.b = 255/255
                            # marker.id = i + 1
                            # marker.type = 1
                            # marker.pose.position.x = x
                            # marker.pose.position.y = y
                            # marker.pose.position.z = z + marker.scale.z/2
                            # marker.pose.orientation = self.mp.yaw_to_quat(theta+raw)

                            # self.marker_array_obs.markers.append(marker)

                # Optional PointRCNN detections.
                # for i, m in enumerate(pred_boxes):
                #     x, y, z, w, h, l, theta = m[0], m[1], m[2], m[3], m[4], m[5], m[6]
                #     m_xy = np.array([[x,y]])
                #     x, y = trans_matrix + rot_matrix @ (m_xy.T)
                #     theta = theta + raw
                #     m_xy_vel  = [0, 0]
                #     self.obstacle_list.append(self.mp.get_obs_tuple(x, y, theta, w+0.5, h+0.5, m_xy_vel))

                #     #####Visulization#########
                #     marker = Marker()
                #     marker.header.frame_id = 'map'
                #     marker.header.seq = 0
                #     marker.header.stamp = rospy.get_rostime()

                #     marker.scale.x = w
                #     marker.scale.y = h
                #     marker.scale.z = l
                #     marker.color.a = 1.0
                #     marker.color.r = 30/255
                #     marker.color.g = 144/255
                #     marker.color.b = 255/255

                #     # marker.id = self.marker_id + 1
                #     # self.marker_id = self.marker_id + 1
                #     marker.id = i + 1
                #     marker.type = 1
                #     marker.pose.position.x = x
                #     marker.pose.position.y = y
                #     marker.pose.position.z = z + marker.scale.z/2
                #     marker.pose.orientation = self.mp.yaw_to_quat(theta)

                #     self.marker_array_obs.markers.append(marker)

                # Publish background and foreground point clouds.

                # self.pc1_bg.header.stamp = rospy.get_rostime()
                # self.pc1_bg.header.frame_id = 'map'

                # if len(global_pc1_bg.shape) == 3:
                #     self.pc1_bg.height = global_pc1_bg.shape[1]
                #     self.pc1_bg.width = global_pc1_bg.shape[0]
                # else:
                #     self.pc1_bg.height = 1
                #     self.pc1_bg.width = len(global_pc1_bg)

                # self.pc1_bg.fields = [
                #     PointField('x', 0, PointField.FLOAT32, 1),
                #     PointField('y', 4, PointField.FLOAT32, 1),
                #     PointField('z', 8, PointField.FLOAT32, 1),
                #     PointField('intensity', 12, PointField.FLOAT32, 1)]
                # self.pc1_bg.is_bigendian = False
                # self.pc1_bg.point_step = 12
                # self.pc1_bg.row_step = self.pc1_bg.point_step * global_pc1_bg.shape[0]
                # self.pc1_bg.is_dense = False
                # self.pc1_bg.data = np.asarray(global_pc1_bg, np.float32).tobytes()

                # 确保global_pc1_bg形状为(N, 4)

                if global_pc1_bg.shape[1] != 4:
                    # 如果需要，可以添加默认的intensity值（如1.0）
                    intensity = np.ones((global_pc1_bg.shape[0], 1))
                    global_pc1_bg = np.hstack((global_pc1_bg, intensity))
                if global_pc1_fg.shape[1] != 4:
                    # 如果需要，可以添加默认的intensity值（如1.0）
                    intensity = np.ones((global_pc1_fg.shape[0], 1))
                    global_pc1_fg = np.hstack((global_pc1_fg, intensity))
                self.pc1_bg = self.create_point_cloud_msg(global_pc1_bg)
                self.pc1_fg = self.create_point_cloud_msg(global_pc1_fg)

    @staticmethod
    def upsample_point_cloud(points, target_num_points):
        """
        随机重复点云数据，将其增加到恒定数量
        :param points: 输入点云数据，形状为 (N, 3) 或 (N, 4)
        :param target_num_points: 目标点数量
        :return: 上采样后的点云数据
        """
        num_points = points.shape[0]
        if num_points >= target_num_points:
            return points

        indices = np.random.choice(num_points, target_num_points - num_points, replace=True)
        additional_points = points[indices]
        upsampled_points = np.vstack((points, additional_points))

        return upsampled_points

    @staticmethod
    def create_point_cloud_msg(points, frame_id='map'):
        """
        创建PointCloud2消息
        :param points: 包含点云数据的numpy数组，形状为(N, 4)，每一行表示 (x, y, z, intensity)
        :param frame_id: 坐标系名称
        :return: PointCloud2消息
        """
        header = rospy.Header()
        header.stamp = rospy.get_rostime()
        header.frame_id = frame_id

        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
            PointField('intensity', 12, PointField.FLOAT32, 1)
        ]

        # 生成点云消息
        point_cloud_msg = pc2.create_cloud(header, fields, points)
        return point_cloud_msg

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
    def calculate_distance(point1, point2):
        """
        计算两个点之间的欧几里得距离。

        参数:
        point1 (tuple): 第一个点的坐标 (x1, y1)。
        point2 (tuple): 第二个点的坐标 (x2, y2)。

        返回:
        float: 两个点之间的距离。
        """
        x1, y1 = point1
        x2, y2 = point2
        distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        return distance

    # @staticmethod
    # def convert_point_cloud_to_image(pcd, resolution = 0.1):

    #     # 获取点云坐标和颜色
    #     points = np.asarray(pcd.points)
    #     colors = np.asarray(pcd.colors)

    #     # 定义鸟瞰图的分辨率和范围
    #     xmin, xmax = np.min(points[:, 0]), np.max(points[:, 0])
    #     ymin, ymax = np.min(points[:, 1]), np.max(points[:, 1])

    #     # 计算鸟瞰图的大小
    #     width = int((xmax - xmin) / resolution) + 1
    #     height = int((ymax - ymin) / resolution) + 1

    #     # 创建空的鸟瞰图图像
    #     birdseye_image = np.ones((height, width, 3), dtype=np.uint8) * 255

    #     # 将点云投影到2D平面并填充鸟瞰图
    #     x_indices = ((points[:, 0] - xmin) / resolution).astype(int)
    #     y_indices = ((points[:, 1] - ymin) / resolution).astype(int)

    #     valid_indices = (x_indices >= 0) & (x_indices < width) & (y_indices >= 0) & (y_indices < height)
    #     x_indices = x_indices[valid_indices]
    #     y_indices = y_indices[valid_indices]
    #     valid_colors = colors[valid_indices]

    #     birdseye_image[y_indices, x_indices] = (valid_colors * 255).astype(np.uint8)

    #     return birdseye_image
    @staticmethod
    def convert_point_cloud_to_image(pcd, resolution=0.1, width=1000, height=1000, point_size=5):
        # 获取点云坐标和颜色
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)

        # 定义鸟瞰图的中心点
        x_center = (np.min(points[:, 0]) + np.max(points[:, 0])) / 2
        y_center = (np.min(points[:, 1]) + np.max(points[:, 1])) / 2

        # 计算鸟瞰图的边界
        xmin = x_center - (width / 2) * resolution
        xmax = x_center + (width / 2) * resolution
        ymin = y_center - (height / 2) * resolution
        ymax = y_center + (height / 2) * resolution

        # 创建一个空白背景图像（白色）
        fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_facecolor('white')
        ax.axis('off')

        # 将点云投影到2D平面并绘制散点图
        # 需要将点的颜色和坐标传递给scatter函数
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=point_size, edgecolor='none')

        # 保存图像到内存中
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)

        return image
