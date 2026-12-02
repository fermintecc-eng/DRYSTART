import time
import json
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from std_msgs.msg import Bool, String
from ads_interfaces.msg import AuthDecision
from ads_ros.protocol import OneShotReceiver


def seconds(t): return t.sec+t.nanosec*1e-9


class VirtualReceiver(Node):
    def __init__(self):
        super().__init__('ads_virtual_receiver')
        self.declare_parameter('vehicle_stationary',True)
        self.declare_parameter('ledger_file',str(Path.home()/'.local'/'state'/'ads'/'ros_consumed.json'))
        self.declare_parameter('allow_simulated',False)
        self.receiver=OneShotReceiver(self.get_parameter('ledger_file').value)
        self.last_reception=time.monotonic()
        self.available=False
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.VOLATILE)
        self.pub=self.create_publisher(Bool,'/ads/virtual_start_event',qos)
        self.audit=self.create_publisher(String,'/ads/receiver_log',qos)
        self.last_audit=None
        self.create_subscription(AuthDecision,'/ads/auth_decision',self.on_decision,qos)
        self.create_timer(0.1,self.watchdog)

    def on_decision(self,m):
        self.last_reception=time.monotonic()
        now=time.time()
        snapshot={'schema_version':1,'instance_id':m.source_instance,'observed_at_unix':now,
                  'camera_ready':m.camera_ready,'closing':False,
                  'decision':{'instance_id':m.source_instance,'attempt_id':m.attempt_id,
                              'issued_at_unix':seconds(m.stamp),'expires_at_unix':seconds(m.valid_until),
                              'algorithm_authorized':m.algorithm_authorized and m.start_observation_valid,
                              'eligible_for_start':m.start_observation_valid,'demo_rgb':m.rgb_demo,'source':'session'}}
        if m.simulated and not self.get_parameter('allow_simulated').value:
            ok,reason=False,'simulated_source_blocked'
        else:
            ok,reason=self.receiver.consume(snapshot,now,stationary=self.get_parameter('vehicle_stationary').value)
        self.available=ok
        self.pub.publish(Bool(data=ok))
        key=(m.source_instance,m.attempt_id,reason)
        if key != self.last_audit:
            record={'source_instance':m.source_instance,'attempt_id':m.attempt_id,'simulated':m.simulated,'accepted':ok,
                    'reason':reason,'received_at_unix':now}
            line=json.dumps(record,ensure_ascii=False)
            self.audit.publish(String(data=line))
            self.get_logger().info(line)
            self.last_audit=key

    def watchdog(self):
        if time.monotonic()-self.last_reception>0.6:
            self.pub.publish(Bool(data=False));self.available=False


def main(args=None):
    rclpy.init(args=args);node=None
    try:
        node=VirtualReceiver();rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node: node.destroy_node()
        rclpy.shutdown()
