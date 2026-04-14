#! /usr/bin/env python3

import cvxpy as cp
import numpy as np
import time
from collections import namedtuple
import sys
from math import inf, sqrt, pi, sin, cos, tan, atan2
from geometry_msgs.msg import Quaternion
from derived_object_msgs.msg import Object
from collections import namedtuple
import time
from RDA_planner.mpc import MPC


car = namedtuple('car', 'G h cone_type wheelbase max_speed max_acce')
obstacle=namedtuple('obstacle', 'center, radius, vertex, cone_type, velocity')
rda_obs_tuple = namedtuple('rda_obs_tuple', 'center radius vertex cone_type velocity') # vertex: 2*number of vertex


class motion_planner:
    def __init__(self, shape, ref_path_list):

        r"""
        @param shape: list of the vehicle shape [length, width, wheelbase, width_wheelbase] 
        @param ref_path_list: the reference path that the vehicle should follow
        """

        self.ref_path_list = ref_path_list
        self.shape = shape
        self.velocity = np.zeros((2, 1))

        "*** YOUR CODE STARTS HERE ***"
        # You can define your own instance attributes here
        # self.ref_path_list = self.trans_ref_path_list(ref_path_list)
        self.reset_MPC_param(obstacle_num=6, sample_time=0.2, abs_steer=1.0, abs_acce_steer=0.02, ws=0.5)

        self.block35_init_vertex = motion_planner.cal_rectangle_vertex(4.7, 1.8)
        # 边界障碍物的长度
        self.boundary_length = 10
        self.boundary_init_vertex = motion_planner.cal_rectangle_vertex(self.boundary_length, 1.8)
        "*** YOUR CODE END HERE ***"

        
    def calculate_velocity(self, robot_state, obstacle_list):
        r"""
        The function of calculating the velocity from the robot and environment information
        
        Some parameters that you may use:
        @param robot_state: 3 *1 matrix,  [x, y, theta(heading direction)] of the robot. 
        
        @param obstacle_list: list of obstacles
        

        Return:
        @param velocity: 2*1 matrix, linear speed, steering. 
                         Notation: The range of linear speed and steering should be normalized in [0, 1] and [-1, 1]
        """

    

        "*** YOUR CODE STARTS HERE ***"
        obstacle_list, distance_list = self.filter_obstacle_list(robot_state, obstacle_list, self.obstacle_num)
        temp_obs_list = self.add_track_boundary(robot_state, obstacle_list)
        self.obstacle_list = temp_obs_list
        obstacle_list= self.process_obstacle(temp_obs_list)

        # obstacle_list= self.process_obstacle_tuple(obstacle_list)
        
        # obstacle_list, distance_list = self.filter_obstacle_tuple(robot_state, obstacle_list, self.obstacle_num)

        opt_vel, info = self.mpc_opt.control(robot_state, 4, obstacle_list)
        if info['arrive'] == True:
            throttle = 0
            steer = 0
            self.steer = 0
        else:
            throttle = round(opt_vel[0, 0], 2) / self.scaling
            steer = - round(opt_vel[1, 0], 2)
            # 一阶低通滤波
            alpha = 0.95
            self.steer = alpha * steer + (1 - alpha) * self.steer
        velocity = np.array([[throttle], 
                             [self.steer]])
        # print("fps: ", 1/(time.time() - start_time))
        "*** YOUR CODE END HERE ***"

        return velocity


    r"""
     You can define your own metohds blow for your planner
    """

    "*** YOUR CODE STARTS HERE ***"

    def cal_car_tuple(self, abs_steer=0.3, abs_acce_steer=0.005):

        # default for limo car

        # G g cone_type wheelbase abs_speed abs_steer abs_acce abs_acce_steer'
        cone_type = 'Rpositive'   # limo wheelbase
        wheelbase = 2.87   # default limo wheelbase
        abs_speed = 4
        abs_steer = abs_steer
        abs_acce = 1
        abs_acce_steer = abs_acce_steer

        vertex = motion_planner.cal_vertex(self.shape)
        G, h = motion_planner.gen_inequal(vertex)

        # car_tuple = car(G, h, cone_type, wheelbase, abs_speed, abs_steer, abs_acce, abs_acce_steer)
        car_tuple = car(G, h, cone_type, wheelbase, [abs_speed, abs_steer], [abs_acce, abs_acce_steer])

        return car_tuple

    @staticmethod  
    def cal_vertex(shape):        
        # angular point when the robot is in the zeros point
        # counterclockwise
        # shape [length, width, wheelbase, wheelbase_w]
        start_x = -(shape[0] - shape[2])/2
        start_y = -shape[1]/2

        point0 = np.array([ [start_x], [start_y] ]) # left bottom point
        point1 = np.array([ [start_x+shape[0]], [start_y] ])
        point2 = np.array([ [start_x+shape[0]], [start_y+shape[1]]])
        point3 = np.array([ [start_x], [start_y+shape[1]]])

        return np.hstack((point0, point1, point2, point3))

    @staticmethod 
    def gen_inequal(vertex):

        G = np.zeros((4, 2)) 
        h = np.zeros((4, 1)) 
        
        for i in range(4):
            if i + 1 < 4:
                pre_point = vertex[:, i]
                next_point = vertex[:, i+1]
            else:
                pre_point = vertex[:, i]
                next_point = vertex[:, 0]
            
            diff = next_point - pre_point
            
            a = diff[1]
            b = -diff[0]
            c = a * pre_point[0] + b * pre_point[1]

            G[i, 0] = a
            G[i, 1] = b
            h[i, 0] = c 

        return G, h

    def cal_obs_tuple(self, x, y, yaw, vx=0, vy=0, is_boundary=False):
        rot_matrix = np.array([ [cos(yaw), -sin(yaw) ], [sin(yaw), cos(yaw)] ])
        tran_matrix = np.array([ [x], [y] ])
        tran_matrix = np.reshape(tran_matrix, (2, 1))
        if is_boundary:
            new_vertex = rot_matrix @ self.boundary_init_vertex + tran_matrix
        else:
            # new_vertex = rot_matrix @ self.block35_init_vertex + tran_matrix
            new_vertex = rot_matrix @ self.block35_init_vertex + tran_matrix
        center = np.array([[x], [y]])
        velocity = np.array([[vx], [vy]])
        obs_tuple = obstacle(center, None, new_vertex, 'Rpositive', velocity)

        return obs_tuple
    
    def cal_obs_tuple_vertex(self, x, y, w, h, yaw, vx=0, vy=0, is_boundary=False):
        rot_matrix = np.array([ [cos(yaw), -sin(yaw) ], [sin(yaw), cos(yaw)] ])
        tran_matrix = np.array([ [x], [y] ])
        tran_matrix = np.reshape(tran_matrix, (2, 1))
        if is_boundary:
            new_vertex = rot_matrix @ self.boundary_init_vertex + tran_matrix
        else:
            # vertex = motion_planner.cal_rectangle_vertex(h, w)
            # new_vertex = rot_matrix @ vertex + tran_matrix
            # new_vertex = rot_matrix @ self.block35_init_vertex + tran_matrix
            if w!=0 and h!=0:
                vertex = motion_planner.cal_rectangle_vertex(h+0.2, w+0.2)
                new_vertex = rot_matrix @ vertex + tran_matrix
            else:
                new_vertex = rot_matrix @ self.block35_init_vertex + tran_matrix       
        center = np.array([[x], [y]])
        velocity = np.array([[vx], [vy]])
        obs_tuple = rda_obs_tuple(None, None, new_vertex, 'Rpositive', velocity)

        return obs_tuple
    #12032881
    def get_obs_tuple(self, x, y, yaw, w, h, velocity):
        rot_matrix = np.array([ [cos(yaw), -sin(yaw) ], [sin(yaw), cos(yaw)] ])
        tran_matrix = np.array([ [x], [y] ])
        tran_matrix = np.reshape(tran_matrix, (2, 1))
        # if is_boundary:
        #     new_vertex = rot_matrix @ self.boundary_init_vertex + tran_matrix
        # else:
        #     new_vertex = rot_matrix @ self.block35_init_vertex + tran_matrix
        # center = np.array([[x], [y]])
        center = np.array([[x], [y]])
        velocity = np.array([[velocity[0]], [velocity[1]]])
        vertex = motion_planner.cal_rectangle_vertex(h, w)
        new_vertex = rot_matrix @ vertex + tran_matrix
        # obs_tuple = obstacle(center, None, new_vertex, 'Rpositive', velocity)

        return rda_obs_tuple(center, None, new_vertex, 'Rpositive', velocity)
     #12032881
    def get_obs_tuple_from_vertex(self, vertex,  velocity):
        # rot_matrix = np.array([ [cos(yaw), -sin(yaw) ], [sin(yaw), cos(yaw)] ])
        # tran_matrix = np.array([ [x], [y] ])
        # tran_matrix = np.reshape(tran_matrix, (2, 1))
        # if is_boundary:
        #     new_vertex = rot_matrix @ self.boundary_init_vertex + tran_matrix
        # else:
        #     new_vertex = rot_matrix @ self.block35_init_vertex + tran_matrix
        # center = np.array([[x], [y]])
        velocity = np.array([[velocity[0]], [velocity[1]]])
        # obs_tuple = obstacle(center, None, new_vertex, 'Rpositive', velocity)

        return rda_obs_tuple(None, None, vertex, 'Rpositive', velocity)

    def reset_MPC_param(self, obstacle_num=0, sample_time=0.4, abs_steer=0.4, abs_acce_steer=0.008, ws=2.5, scaling=10, receding=10):
        # 调节速度
        # 7.5 大概对应30km/h 
        # 4.5 大概对应80km/h 
        self.scaling = scaling # 7.5 
        self.obstacle_num = obstacle_num 
        self.steer = 0
        receding = receding
        sample_time = sample_time #
        iter_num = 2
        car_tuple = self.cal_car_tuple(abs_steer, abs_acce_steer)
        obstacle_template_list = [{'edge_num': 4, 'obstacle_num': self.obstacle_num, 'cone_type': 'Rpositive'}] 
        try:
            cur_index = self.mpc_opt.cur_index
        except:
            cur_index = 0
        self.mpc_opt = MPC(car_tuple, self.ref_path_list, receding=receding, sample_time=sample_time, process_num=1, iter_num=iter_num, ro1=200, obstacle_template_list=obstacle_template_list, max_sd=1.0 ,min_sd=0.25, ws=ws, wu=0.2, slack_gain=10)
        self.mpc_opt.cur_index = cur_index
    @staticmethod  
    def cal_rectangle_vertex(length, width):        
        # angular point when the robot is in the zeros point
        # counterclockwise
        # shape [length, width, wheelbase, wheelbase_w]
        start_x = -length/2
        start_y = -width/2

        point0 = np.array([ [start_x], [start_y] ]) # left bottom point
        point1 = np.array([ [start_x+length], [start_y] ])
        point2 = np.array([ [start_x+length], [start_y+width]])
        point3 = np.array([ [start_x], [start_y+width]])

        return np.hstack((point0, point1, point2, point3))
    
    def process_obstacle_tuple(self, obstacle_list):
        temp_obstacle_list = []
        for obs in obstacle_list:
            pose_x = float(obs[0])
            pose_y = float(obs[1])  
            yaw = float(obs[2])
            vel_x = float(obs[3])
            vel_y = float(obs[4])
            w = float(obs[5])
            h = float(obs[6])
            obstacle_tuple = self.cal_obs_tuple_vertex(pose_x, pose_y, w, h, yaw, vel_x, vel_y, is_boundary=False)
            # obstacle_tuple = self.cal_obs_tuple(pose_x, pose_y, yaw, vel_x, vel_y, is_boundary=False)
            temp_obstacle_list.append(obstacle_tuple)
        return temp_obstacle_list

    def process_obstacle(self, obstacle_list):

        obs_list = []
        for object_data in obstacle_list:
            pose_x = object_data.pose.position.x
            pose_y = object_data.pose.position.y
            quat = object_data.pose.orientation   
            yaw = motion_planner.quat_to_yaw(quat) 
            vel_x =  object_data.twist.linear.x  
            vel_y =  object_data.twist.linear.y 
            if object_data.id == "boundary":
                obstacle_tuple = self.cal_obs_tuple(pose_x, pose_y, yaw, is_boundary=True)
            else:       
                obstacle_tuple = self.cal_obs_tuple(pose_x, pose_y, yaw, vel_x, vel_y, is_boundary=False)
            obs_list.append(obstacle_tuple)
        return obs_list
    
    def add_track_boundary(self, robot_state, obstacle_list):
        temp_obstacle_list = []
        # _, min_ind = self.mpc_opt.closest_point(robot_state, self.ref_path_list, self.mpc_opt.cur_index)
        # obs_left, obs_right = Object(), Object()
        # obs_left_x, obs_left_y = self.transform_coordinates(self.ref_path_list[min_ind][0], self.ref_path_list[min_ind][1], self.ref_path_list[min_ind][2], y_diff=6.5,x_diff=self.boundary_length/2+2)
        # obs_right_x, obs_right_y = self.transform_coordinates(self.ref_path_list[min_ind][0], self.ref_path_list[min_ind][1], self.ref_path_list[min_ind][2], y_diff=-6.5,x_diff=self.boundary_length/2+2)
        # obs_left.pose.position.x = obs_left_x
        # obs_left.pose.position.y = obs_left_y
        # obs_left.pose.position.z = 0.5
        # obs_left.id = "boundary"
        # obs_left.pose.orientation = motion_planner.yaw_to_quat(self.ref_path_list[min_ind][2])
        # obs_right.pose.position.x = obs_right_x
        # obs_right.pose.position.y = obs_right_y
        # obs_right.pose.position.z = 0.5
        # obs_right.id = "boundary"

        # obs_right.pose.orientation = motion_planner.yaw_to_quat(self.ref_path_list[min_ind][2])
        # temp_obstacle_list.append(obs_left)
        # temp_obstacle_list.append(obs_right)
        for obs in obstacle_list:
            obs_object = Object()
            obs_object.pose.position.x = float(obs[0])
            obs_object.pose.position.y = float(obs[1])
            obs_object.pose.position.z = 0.5   
            obs_object.pose.orientation = motion_planner.yaw_to_quat(float(obs[2]))
            # obs_object.twist.linear.x = float(obs[3])
            # obs_object.twist.linear.y = float(obs[4])
            temp_obstacle_list.append(obs_object)
        return temp_obstacle_list
    
    def filter_obstacle_tuple(self, robot_state, obstacle_list, obs_num=2):
        obs_list = []
        distance = []
        if len(obstacle_list) > 0:
            for object_data in obstacle_list:
                pose_x= object_data.center[0]
                pose_y = object_data.center[1]
                d = sqrt((pose_x - robot_state[0, 0])**2 + (pose_y - robot_state[1, 0])**2)
                distance.append(d)
            distance = np.array(distance)
            index = np.argsort(distance)
        if len(obstacle_list) > obs_num:
            for i in range(obs_num):
                obs_list.append(obstacle_list[index[i]])
            return obs_list, distance
        else:
            return obstacle_list, distance
            # temp_obs = list(np.zeros((obs_num-len(obstacle_list), 3)))
            # temp_obs = self.add_track_boundary(robot_state, temp_obs)
            # obstacle_list += self.process_obstacle(temp_obs)
            # return obstacle_list, distance
        

    def filter_obstacle_list(self, robot_state, obstacle_list, obs_num=2):
        # 筛选出最近的obs_num个障碍物
        obs_list = []
        distance = []
        if len(obstacle_list) > 0:
            for object_data in obstacle_list:
                d = sqrt((object_data[0] - robot_state[0, 0])**2 + (object_data[1] - robot_state[1, 0])**2)
                distance.append(d)
            distance = np.array(distance)
            index = np.argsort(distance)
        if len(obstacle_list) > obs_num:
            for i in range(obs_num):
                obs_list.append(obstacle_list[index[i]])
            return obs_list, distance
        elif len(obstacle_list) == obs_num:
            return obstacle_list, distance
        else:
            return obstacle_list + list(np.zeros((obs_num-len(obstacle_list), 7))), distance

        def filter_obstacle_tuple_list(self, robot_state, obstacle_list, obs_num=2):
            # 筛选出最近的obs_num个障碍物
            obs_list = []
            distance = []
            if len(obstacle_list) > 0:
                for object_data in obstacle_list:
                    print(object_data.vertex)
                    pose_x = object_data.velocity[0]
                    pose_y = object_data.velocity[1]
                    d = sqrt((pose_x - robot_state[0, 0])**2 + (pose_y - robot_state[1, 0])**2)
                    distance.append(d)
                distance = np.array(distance)
                index = np.argsort(distance)
            if len(obstacle_list) > obs_num:
                for i in range(obs_num):
                    obs_list.append(obstacle_list[index[i]])
                return obs_list, distance
            else:
                return obstacle_list, distance
            # elif len(obstacle_list) == obs_num:
            #     return obstacle_list, distance
            # else:
            #     return obstacle_list + list(np.zeros((obs_num-len(obstacle_list), 3))), distance

    @staticmethod
    def quat_to_yaw(quater):
         
        w = quater.w
        x = quater.x
        y = quater.y
        z = quater.z

        raw = atan2(2* ( w*z + x *y), 1 - 2 * (pow(z, 2) + pow(y, 2)))

        return raw

    @staticmethod
    def yaw_to_quat(yaw):
         
        w = cos(yaw/2)
        x = 0
        y = 0
        z = sin(yaw/2)

        quat = Quaternion(w=w, x=x, y=y, z=z)

        return quat

    def transform_coordinates(self, x, y, yaw, x_diff, y_diff):

        # 创建一个变换矩阵，将物体的坐标从物体坐标系转换回世界坐标系
        matrix = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

        # 9, -2
        # 将这两个变换矩阵应用于物体的当前坐标
        transformed_coordinates = np.dot(matrix, ([x_diff , y_diff, 0])) + np.array([float(x), float(y), 0])
        return float(transformed_coordinates[0]), float(transformed_coordinates[1])

    # 平移
    def trans_ref_path_list(self, ref_path_list):
        new_ref_path_list = np.zeros_like(ref_path_list)
        for i in range(len(ref_path_list)):
            new_ref_point = self.transform_coordinates(ref_path_list[i][0], ref_path_list[i][1], ref_path_list[i][2], x_diff=0, y_diff=3.5)
            new_ref_path_list[i][0] = new_ref_point[0]
            new_ref_path_list[i][1] = new_ref_point[1]
            new_ref_path_list[i][2] = ref_path_list[i][2]
        return new_ref_path_list
    "*** YOUR CODE END HERE ***"







    










