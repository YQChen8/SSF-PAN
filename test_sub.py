# import rospy
# from nav_msgs.msg import Odometry, Path

# def odometry_callback(data):
#     rospy.loginfo("Received odometry message")

# rospy.init_node('run')
# rospy.Subscriber("/carla/ego_vehicle/odometry", Odometry, odometry_callback)    
# rospy.spin()

import rospy

from std_msgs.msg import String

def callback(data):
    rospy.loginfo(rospy.get_caller_id() + "I heard %s", data.data)

rospy.init_node('subscriber_node')
rospy.Subscriber('chatter', String, callback)
rospy.spin()