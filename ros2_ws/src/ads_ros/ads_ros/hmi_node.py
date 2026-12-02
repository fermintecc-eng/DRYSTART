import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Bool, String

from ads_interfaces.msg import AuthDecision
from ads_ros.hmi_state import get_status


class Hmi(Node):
    def __init__(self):
        super().__init__('ads_hmi')
        self.declare_parameter('allow_simulated', False)
        self.allow_simulated = self.get_parameter('allow_simulated').value
        self.latest = None, 0.0
        self.last_status = None
        page = files('ads_ros').joinpath('hmi.html').read_bytes()
        status = self.status

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/':
                    body, mime = page, 'text/html; charset=utf-8'
                elif self.path == '/estado':
                    body = json.dumps(status().as_json()).encode()
                    mime = 'application/json'
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 8181), Handler)
        qos = QoSProfile(depth=1)
        self.auth = self.create_publisher(Bool, '/ads/auth_ok', qos)
        self.status_topic = self.create_publisher(String, '/ads/status', qos)
        self.create_subscription(AuthDecision, '/ads/auth_decision', self.on_decision, qos)
        self.create_timer(0.1, self.publish_status)
        self.http_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.http_thread.start()
        self.get_logger().info('HMI ADS: http://127.0.0.1:8181')

    def on_decision(self, message):
        self.latest = message, time.monotonic()

    def status(self):
        message, received = self.latest
        return get_status(message, time.monotonic() - received, time.time(),
                          allow_simulated=self.allow_simulated)

    def publish_status(self):
        status = self.status()
        self.auth.publish(Bool(data=status.auth_ok))
        self.status_topic.publish(String(data=status.code))
        if status.code != self.last_status:
            self.last_status = status.code
            self.get_logger().info(f'{status.code} | {status.reason} | {status.attempt_id or "-"}')

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.http_thread.join()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = Hmi()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
