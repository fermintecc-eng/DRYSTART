import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from sensor_msgs.msg import CompressedImage
from ads_interfaces.msg import AuthDecision
from ads_ros.protocol import validate_snapshot


def assign_time(target,seconds):
    target.sec=int(seconds)
    target.nanosec=int((seconds-int(seconds))*1_000_000_000)


class HttpBridge(Node):
    def __init__(self):
        super().__init__('ads_http_bridge')
        self.declare_parameter('url','http://127.0.0.1:8000')
        self.declare_parameter('token_file','')
        self.declare_parameter('publish_rgb',False)
        self.url=self.get_parameter('url').value.rstrip('/')
        if self.url not in ('http://127.0.0.1:8000','http://localhost:8000'):
            raise ValueError('Esta demo usa solo HTTP loopback, puerto 8000.')
        token_path=Path(self.get_parameter('token_file').value).expanduser()
        self.token=token_path.read_text().strip()
        if len(self.token)<24: raise ValueError('Token inválido')
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.VOLATILE)
        self.pub=self.create_publisher(AuthDecision,'/ads/auth_decision',qos)
        self.health=self.create_publisher(Bool,'/ads/source_available',qos)
        self.image=self.create_publisher(CompressedImage,'/ads/rgb/image/compressed',qos) if self.get_parameter('publish_rgb').value else None
        self.seen_frame=None
        self.last_ok=None
        self.create_service(SetBool, '/ads/session/set_active', self.set_active)
        self.create_timer(0.2,self.tick)

    def request(self, path, data=None, timeout=0.15):
        headers = {'X-ADS-Token': self.token}
        if data is not None:
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request(self.url + path, data=data, headers=headers)
        return urllib.request.urlopen(request, timeout=timeout)

    def set_active(self, request, response):
        data = json.dumps({'active': request.data}).encode()
        try:
            with self.request('/api/integracion/solicitud', data, timeout=1.0) as reply:
                result = json.load(reply)
        except urllib.error.HTTPError as error:
            with error:
                try:
                    result = json.load(error)
                except ValueError:
                    result = {'error': f'El controlador respondió HTTP {error.code}.'}
        except (OSError, ValueError):
            result = {'error': 'No se pudo confirmar la solicitud con el controlador ADS.'}
        response.success = result.get('ok') is True
        response.message = (
            ('Verificación solicitada.' if request.data else 'Sesión externa terminada.')
            if response.success else result.get('error', 'Solicitud rechazada.')
        )
        return response

    def tick(self):
        msg=AuthDecision()
        valid=False; camera=False
        try:
            with self.request('/api/integracion/estado') as f: snapshot=json.load(f)
            current=time.time()
            valid,reason=validate_snapshot(snapshot,current)
            camera=snapshot.get('camera_ready') is True and not snapshot.get('closing')
            d=snapshot.get('decision') or {}
            msg.source_instance=str(snapshot.get('instance_id',''))
            msg.attempt_id=str(d.get('attempt_id',''))
            msg.subject_id=str(d.get('subject_id',''))
            msg.algorithm_authorized=d.get('algorithm_authorized') is True
            msg.rgb_demo=d.get('demo_rgb') is not False
            assign_time(msg.stamp,float(d.get('issued_at_unix',current)))
            assign_time(msg.valid_until,float(d.get('expires_at_unix',current)))
            phase = snapshot.get('phase')
            if camera and reason not in ('invalid_schema', 'stale_source'):
                if phase == 'ingresando':
                    reason = 'checking'
                    valid = False
                elif phase == 'inicio':
                    reason = 'no_decision'
                    valid = False
                elif not msg.algorithm_authorized and reason in (
                    'not_authorized', 'expired_or_future', 'rgb_demo'
                ):
                    reason = str(d.get('reason') or reason)
            msg.reason = reason
        except Exception as e:
            valid = camera = False
            current = time.time()
            msg.reason='source_unavailable'
            assign_time(msg.stamp,current); assign_time(msg.valid_until,current)
            if self.last_ok is not False: self.get_logger().warning(f'Fuente no disponible: {type(e).__name__}')
            self.last_ok=False
        else:
            self.last_ok=True
        msg.start_observation_valid=valid
        msg.camera_ready=camera
        msg.simulated=False
        # Repeated publications keep the original attempt ID and expiry.
        self.pub.publish(msg)
        self.health.publish(Bool(data=camera))
        if self.image and camera:
            try:
                with self.request('/api/integracion/rgb.jpg') as f:
                    frame=f.headers.get('X-ADS-Frame-ID'); stamp=float(f.headers['X-ADS-Capture-Unix']); data=f.read()
                if frame!=self.seen_frame and 0<=time.time()-stamp<=0.85:
                    image=CompressedImage(); image.format='jpeg'; image.header.frame_id='ads_color_optical_frame'
                    assign_time(image.header.stamp,stamp); image.data=data
                    self.image.publish(image); self.seen_frame=frame
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node=None
    try:
        node=HttpBridge();rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node: node.destroy_node()
        rclpy.try_shutdown()
