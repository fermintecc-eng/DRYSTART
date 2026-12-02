from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('token_file',description='Token del programa ADS, ruta accesible desde Linux'),
        Node(package='ads_ros',executable='http_bridge',output='screen',
             parameters=[{'token_file':LaunchConfiguration('token_file')}]),
        Node(package='ads_ros',executable='virtual_receiver',output='screen',
             parameters=[{'allow_simulated':False}]),
    ])
