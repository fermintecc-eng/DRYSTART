"""Synthetic transport test. No camera input, embeddings, or vehicle output."""
import time
import uuid
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from ads_interfaces.msg import AuthDecision

def stamp(target, seconds):
    target.sec=int(seconds)
    target.nanosec=int((seconds-int(seconds))*1e9)

class DemoPublisher(Node):
    def __init__(self):
        super().__init__('ads_demo_publisher')
        self.instance='SIM-'+uuid.uuid4().hex
        self.started=time.monotonic()
        self.cycle=-1
        self.fresh=None
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)
        self.pub=self.create_publisher(AuthDecision,'/ads/auth_decision',qos)
        self.create_timer(.2,self.tick)
        self.get_logger().warning('SIMULACION: prueba de transporte sin cámara ni autenticación real.')

    def tick(self):
        elapsed=time.monotonic()-self.started
        cycle=int(elapsed//20)
        phase=int(elapsed%20)//4
        now=time.time()
        if cycle != self.cycle:
            self.cycle=cycle
            self.fresh=None
        m=AuthDecision()
        m.simulated=True
        m.source_instance=self.instance
        m.subject_id='SIMULADO'
        m.rgb_demo=False
        m.camera_ready=phase != 0
        m.attempt_id=f'{self.instance}-{cycle}-{phase}'
        m.algorithm_authorized=False
        m.start_observation_valid=False
        issued,expiry=now,now+2
        if phase == 0:
            m.reason='simulated_no_face'
        elif phase == 1:
            if self.fresh is None:self.fresh=(m.attempt_id,now,now+2)
            m.attempt_id,issued,expiry=self.fresh
            m.algorithm_authorized=True
            m.start_observation_valid=True
            m.reason='simulated_authorized'
        elif phase == 2:
            m.reason='simulated_unknown_person'
        elif phase == 3:
            issued,expiry=now-4,now-2
            m.algorithm_authorized=True
            m.start_observation_valid=True
            m.reason='simulated_expired'
        else:
            if self.fresh:m.attempt_id,issued,expiry=self.fresh
            m.algorithm_authorized=True
            m.start_observation_valid=True
            m.reason='simulated_old_replay'
        stamp(m.stamp,issued);stamp(m.valid_until,expiry)
        self.pub.publish(m)

def main(args=None):
    rclpy.init(args=args);node=None
    try:
        node=DemoPublisher();rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node:node.destroy_node()
        rclpy.shutdown()
