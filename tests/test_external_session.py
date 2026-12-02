import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_api


class ExternalSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_api.ApiTests.setUpClass()
        cls.addClassCleanup(test_api.ApiTests.tearDownClass)
        cls.module = test_api.ApiTests.module

    def setUp(self):
        self.started = threading.Event()
        self.finish = threading.Event()
        self.session = self.module.SesionConductor(lambda: None)
        ready = threading.Event()
        ready.set()
        camera = SimpleNamespace(
            modelos_listos=ready,
            resumen=lambda: {'camara': True, 'demo_rgb': False, 'aviso': ''},
        )
        patches = {
            'cam': camera,
            'sesion': self.session,
            'lista_personas': lambda _: ['U01'],
            'cargar_banco': lambda _: {},
            'verificar_ingreso': self.verify,
        }
        for name, value in patches.items():
            replacement = patch.object(self.module, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.addCleanup(self.session.cerrar)
        self.addCleanup(self.finish.set)
        self.client = self.module.app.test_client()
        self.headers = {'X-ADS-Token': self.module.INTEGRATION.token}
        self.module.INTEGRATION.clear()

    def verify(self, *args, **kwargs):
        self.started.set()
        self.finish.wait(2)
        return self.module.resultado_verificacion(time.monotonic(), 'autorizado', '-', 'U01')

    def request(self, active):
        return self.client.post('/api/integracion/solicitud', headers=self.headers,
                                json={'active': active})

    def snapshot(self):
        return self.client.get('/api/integracion/estado', headers=self.headers).json

    def test_token_and_boolean_required(self):
        result = self.client.post('/api/integracion/solicitud', json={'active': True})
        self.assertEqual(result.status_code, 403)
        self.assertEqual(self.request('false').status_code, 400)
        self.assertIsNone(self.snapshot()['decision'])

    def test_actual_session_publishes_then_revokes(self):
        self.assertTrue(self.request(True).json['ok'])
        self.assertTrue(self.started.wait(1))
        self.assertEqual(self.snapshot()['phase'], 'ingresando')
        self.assertFalse(self.request(True).json['ok'])
        self.finish.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and self.snapshot()['phase'] != 'listo':
            time.sleep(0.01)
        decision = self.snapshot()['decision']
        self.assertTrue(decision['eligible_for_start'])
        self.assertTrue(self.request(False).json['ok'])
        self.assertEqual(self.snapshot()['phase'], 'inicio')
        self.assertFalse(self.snapshot()['decision']['eligible_for_start'])

    def test_cancel_in_flight_cannot_authorize(self):
        self.assertTrue(self.request(True).json['ok'])
        self.assertTrue(self.started.wait(1))
        self.assertTrue(self.request(False).json['ok'])
        self.finish.set()
        self.session.cerrar()
        self.assertFalse(self.session.hilo.is_alive())
        self.assertIsNone(self.snapshot()['decision'])

    def test_external_stop_respects_panel_owner(self):
        self.client.get('/')
        self.assertTrue(self.client.post('/api/acceso/iniciar').json['ok'])
        self.assertTrue(self.started.wait(1))
        self.assertFalse(self.request(False).json['ok'])
        self.assertTrue(self.client.post('/api/acceso/salir').json['ok'])
