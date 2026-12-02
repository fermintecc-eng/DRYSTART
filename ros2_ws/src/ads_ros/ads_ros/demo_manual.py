"""Interactive synthetic source for the HMI and the CARLA demo."""
import time
import uuid

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_srvs.srv import SetBool

from ads_interfaces.msg import AuthDecision
from ads_ros.demo_publisher import stamp


SCENARIOS = {
    'authorized': 'simulated_authorized',
    'denied': 'desconocido',
    'no_face': 'sin_rostro',
    'camera_error': 'falla_camara',
}


class ManualDemo(Node):
    def __init__(self):
        super().__init__('ads_demo_manual')
        self.declare_parameter('scenario', 'authorized')
        self.instance = 'SIM-' + uuid.uuid4().hex
        self.attempt = ''
        self.ready_at = 0.0
        self.issued = None
        self.scenario = ''
        self.output = self.create_publisher(AuthDecision, '/ads/auth_decision', QoSProfile(depth=1))
        self.create_service(SetBool, '/ads/session/set_active', self.set_active)
        self.create_timer(0.2, self.tick)
        self.get_logger().info('Fuente simulada. Solicita un intento por /ads/session/set_active.')

    def set_active(self, request, response):
        if not request.data:
            self.attempt = ''
            response.success, response.message = True, 'Simulación detenida.'
            return response
        scenario = self.get_parameter('scenario').value
        if scenario not in SCENARIOS:
            response.message = 'Escenarios: ' + ', '.join(SCENARIOS)
            return response
        self.scenario = scenario
        self.attempt = uuid.uuid4().hex
        self.ready_at = time.monotonic() + 0.8
        self.issued = None
        response.success, response.message = True, 'Verificación simulada solicitada.'
        return response

    def tick(self):
        now = time.time()
        msg = AuthDecision(simulated=True, source_instance=self.instance, camera_ready=True)
        msg.reason = 'no_decision'
        if self.attempt:
            msg.attempt_id = self.attempt
            msg.reason = 'checking'
            if time.monotonic() >= self.ready_at:
                if self.issued is None:
                    self.issued = now
                msg.reason = SCENARIOS[self.scenario]
                msg.camera_ready = self.scenario != 'camera_error'
                msg.algorithm_authorized = self.scenario == 'authorized'
                msg.start_observation_valid = msg.algorithm_authorized and now < self.issued + 2
                stamp(msg.stamp, self.issued)
                stamp(msg.valid_until, self.issued + 2)
        self.output.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ManualDemo()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
