import importlib.util
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.previous=os.environ.get('ADS_DATA_DIR')
        os.environ['ADS_DATA_DIR']=cls.tmp.name
        path=Path(__file__).resolve().parents[1]/'drive_start.py'
        spec=importlib.util.spec_from_file_location('ads_test_app',path)
        cls.module=importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name]=cls.module
        spec.loader.exec_module(cls.module)
        cls.module.cam=SimpleNamespace(resumen=lambda:{'camara':True})
        cls.module.sesion=SimpleNamespace(cerrando=False,apagado=None,
                                         cond=threading.Condition(),fase='inicio')
        cls.client=cls.module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        if cls.previous is None: os.environ.pop('ADS_DATA_DIR',None)
        else: os.environ['ADS_DATA_DIR']=cls.previous

    def test_token_required(self):
        self.assertEqual(self.client.get('/api/integracion/estado').status_code,403)
        r=self.client.get('/api/integracion/estado',headers={'X-ADS-Token':self.module.INTEGRATION.token})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json['schema_version'],1)

    def test_public_host_rejected(self):
        self.assertEqual(self.client.get('/api/integracion/estado',base_url='http://example.com').status_code,400)

    def test_image_api_opt_in(self):
        os.environ.pop('ADS_ENABLE_FRAME_API',None)
        r=self.client.get('/api/integracion/rgb.jpg',headers={'X-ADS-Token':self.module.INTEGRATION.token})
        self.assertEqual(r.status_code,404)


if __name__=='__main__': unittest.main()
