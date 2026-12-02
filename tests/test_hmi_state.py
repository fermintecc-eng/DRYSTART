import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros2_ws' / 'src' / 'ads_ros'))
from ads_ros.hmi_state import get_status


def decision(**changes):
    fields = {
        'source_instance': 'source',
        'attempt_id': 'attempt',
        'reason': 'authorized_observation',
        'stamp': SimpleNamespace(sec=100, nanosec=0),
        'valid_until': SimpleNamespace(sec=102, nanosec=0),
        'simulated': False,
        'camera_ready': True,
        'algorithm_authorized': True,
        'start_observation_valid': True,
        'rgb_demo': False,
    }
    return SimpleNamespace(**(fields | changes))


class HmiStatusTests(unittest.TestCase):
    def test_authorize_only_during_original_window(self):
        message = decision()
        self.assertTrue(get_status(message, 0.2, 100.5, allow_simulated=False).auth_ok)
        self.assertEqual(get_status(message, 0.1, 102, allow_simulated=False).code, 'EXPIRED')
        self.assertFalse(get_status(message, 0.1, 102, allow_simulated=False).auth_ok)

    def test_camera_and_transport_fail_independently(self):
        self.assertEqual(get_status(decision(camera_ready=False), 0, 100, allow_simulated=False).code, 'ERROR')
        self.assertEqual(get_status(decision(), 0.8, 100, allow_simulated=False).code, 'UNAVAILABLE')

    def test_simulated_mode_is_explicit(self):
        message = decision(simulated=True)
        self.assertTrue(get_status(message, 0, 100, allow_simulated=True).auth_ok)
        self.assertFalse(get_status(message, 0, 100, allow_simulated=False).auth_ok)

    def test_statuses_are_distinct(self):
        for cause, status in [('sin_rostro', 'NO_FACE'), ('desconocido', 'DENIED'),
                              ('checking', 'CHECKING'), ('no_decision', 'IDLE'),
                              ('error_proceso', 'ERROR')]:
            with self.subTest(cause=cause):
                message = decision(reason=cause, algorithm_authorized=False)
                self.assertEqual(get_status(message, 0, 100, allow_simulated=False).code, status)

    def test_display_does_not_grant_rgb_or_periodic_result(self):
        rgb = decision(rgb_demo=True)
        periodic = decision(start_observation_valid=False)
        self.assertEqual(get_status(rgb, 0, 100, allow_simulated=False).code, 'RGB_DEMO')
        self.assertFalse(get_status(periodic, 0, 100, allow_simulated=False).auth_ok)
