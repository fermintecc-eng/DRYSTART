from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='ads_ros',executable='demo_publisher',output='screen'),
        Node(package='ads_ros',executable='virtual_receiver',output='screen',
             parameters=[{'allow_simulated':True}]),
    ])
