import rospy
import geometry_msgs.msg
from visualization_msgs.msg import Marker
from config import HORIZONTAL_QUAT

def make_pose(x, y, z):
    p = geometry_msgs.msg.Pose()
    p.orientation.x = HORIZONTAL_QUAT[0]
    p.orientation.y = HORIZONTAL_QUAT[1]
    p.orientation.z = HORIZONTAL_QUAT[2]
    p.orientation.w = HORIZONTAL_QUAT[3]
    p.position.x, p.position.y, p.position.z = x, y, z
    return p

def publish_target_marker(pub, x, y, z):
    marker = Marker()
    marker.header.frame_id = "base_link" 
    marker.header.stamp = rospy.Time.now()
    marker.ns = "target_tracking"
    marker.id = 0
    marker.type = Marker.SPHERE
    marker.action = Marker.ADD
    marker.pose.position.x = x
    marker.pose.position.y = y
    marker.pose.position.z = z
    marker.pose.orientation.w = 1.0
    marker.scale.x = 0.03
    marker.scale.y = 0.03
    marker.scale.z = 0.03
    marker.color.r = 0.0
    marker.color.g = 1.0
    marker.color.b = 0.0
    marker.color.a = 0.8
    marker.lifetime = rospy.Duration(0.5)
    pub.publish(marker)