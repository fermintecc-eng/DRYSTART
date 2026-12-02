from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    demo = LaunchConfiguration('demo')
    token = LaunchConfiguration('token_file')
    return LaunchDescription([
        DeclareLaunchArgument('demo', default_value='true'),
        DeclareLaunchArgument('token_file', default_value=''),
        Node(package='ads_ros', executable='demo_manual', output='screen',
             condition=IfCondition(demo)),
        Node(package='ads_ros', executable='http_bridge', output='screen',
             condition=UnlessCondition(demo),
             parameters=[{'token_file': ParameterValue(token, value_type=str)}]),
        Node(package='ads_ros', executable='virtual_receiver', output='screen',
             parameters=[{'allow_simulated': ParameterValue(demo, value_type=bool),
                          'vehicle_stationary': True}]),
        Node(package='ads_ros', executable='hmi', output='screen',
             parameters=[{'allow_simulated': ParameterValue(demo, value_type=bool)}]),
    ])
