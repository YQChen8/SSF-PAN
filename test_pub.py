import rospy
from std_msgs.msg import String

rospy.init_node('publisher_node')
pub = rospy.Publisher('chatter', String, queue_size=10)

rate = rospy.Rate(1)
while not rospy.is_shutdown():
    msg = "Hello, world!"
    rospy.loginfo(msg)
    pub.publish(msg)
    rate.sleep()
