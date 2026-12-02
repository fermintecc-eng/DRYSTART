"""Executable protocol checks without claiming ROS runtime or camera validation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path=Path(__file__).resolve().parents[1]/'ros2_ws/src/ads_ros/ads_ros/protocol.py'
spec=importlib.util.spec_from_file_location('ros_protocol_under_test',path)
protocol=importlib.util.module_from_spec(spec);spec.loader.exec_module(protocol)

def snapshot():
    return {'schema_version':1,'instance_id':'instance','observed_at_unix':100.,
            'camera_ready':True,'closing':False,
            'decision':{'instance_id':'instance','attempt_id':'attempt',
                        'issued_at_unix':100.,'expires_at_unix':102.,
                        'demo_rgb':False,'algorithm_authorized':True,
                        'eligible_for_start':True,'source':'session'}}

class InstalledRosProtocolTests(unittest.TestCase):
    def test_valid_then_replay(self):
        r=protocol.OneShotReceiver();s=snapshot()
        self.assertEqual(r.consume(s,100.2),(True,'virtual_start_accepted'))
        self.assertEqual(r.consume(s,100.3),(False,'already_consumed'))

    def test_expired_and_denied(self):
        s=snapshot();self.assertFalse(protocol.validate_snapshot(s,102.1)[0])
        s['decision']['algorithm_authorized']=False
        self.assertEqual(protocol.validate_snapshot(s,100.2),(False,'not_authorized'))

    def test_unavailable_source_and_rgb(self):
        s=snapshot();s['camera_ready']=False
        self.assertEqual(protocol.validate_snapshot(s,100.2),(False,'camera_unavailable'))
        s['camera_ready']=True;s['decision']['demo_rgb']=True
        self.assertEqual(protocol.validate_snapshot(s,100.2),(False,'rgb_demo'))

    def test_persisted_consumption_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'consumed.json';s=snapshot()
            self.assertTrue(protocol.OneShotReceiver(p).consume(s,100.2)[0])
            self.assertEqual(protocol.OneShotReceiver(p).consume(s,100.3),(False,'already_consumed'))

    def test_clock_and_instance_mismatch(self):
        s=snapshot();s['decision']['instance_id']='other'
        self.assertFalse(protocol.validate_snapshot(s,100.2)[0])
        s=snapshot();s['decision']['issued_at_unix']=float('nan')
        self.assertEqual(protocol.validate_snapshot(s,100.2),(False,'invalid_time'))

if __name__=='__main__':unittest.main()
