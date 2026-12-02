import tempfile
import unittest
from pathlib import Path
from ads.integration import IntegrationState,OneShotReceiver,validate_snapshot


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state=IntegrationState(self.tmp.name)
        self.state.record({'autorizado':True,'persona':'U01','causa':'-','confianza':0.7},demo_rgb=False,eligible=True)
        self.snapshot=self.state.snapshot(True)
        self.now=self.snapshot['observed_at_unix']

    def test_accept_and_consume_once(self):
        receiver=OneShotReceiver()
        self.assertEqual(receiver.consume(self.snapshot,self.now),(True,'virtual_start_accepted'))
        self.assertEqual(receiver.consume(self.snapshot,self.now),(False,'already_consumed'))

    def test_camera_and_rgb_fail_closed(self):
        self.snapshot['camera_ready']=False
        self.assertFalse(validate_snapshot(self.snapshot,self.now)[0])
        self.snapshot['camera_ready']=True
        self.snapshot['decision']['demo_rgb']=True
        self.assertEqual(validate_snapshot(self.snapshot,self.now),(False,'rgb_demo'))

    def test_expiry_not_renewed_by_polling(self):
        original=self.state.last['expires_at_unix']
        polled=self.state.snapshot(True)
        self.assertEqual(original,polled['decision']['expires_at_unix'])
        polled['observed_at_unix']=original+0.1
        self.assertEqual(validate_snapshot(polled,original+0.1),(False,'expired_or_future'))

    def test_source_stale_future_malformed(self):
        self.assertFalse(validate_snapshot(self.snapshot,self.now+1.1)[0])
        self.snapshot['decision']['issued_at_unix']=float('nan')
        self.assertFalse(validate_snapshot(self.snapshot,self.now)[0])

    def test_revoke_and_periodic_are_ineligible(self):
        self.state.revoke('session_ended')
        self.assertFalse(validate_snapshot(self.state.snapshot(True),self.now)[0])
        self.state.record({'autorizado':True},demo_rgb=False,eligible=False)
        self.assertFalse(validate_snapshot(self.state.snapshot(True),self.now)[0])

    def test_motion_and_restart_do_not_reuse_event(self):
        receiver=OneShotReceiver()
        self.assertEqual(receiver.consume(self.snapshot,self.now,stationary=False),(False,'vehicle_not_stationary'))
        self.assertTrue(receiver.consume(self.snapshot,self.now)[0])
        self.snapshot['instance_id']='wrong-instance'
        self.assertFalse(validate_snapshot(self.snapshot,self.now)[0])

    def test_consumption_survives_receiver_restart(self):
        ledger=Path(self.tmp.name)/'consumed.json'
        first=OneShotReceiver(ledger)
        self.assertTrue(first.consume(self.snapshot,self.now)[0])
        restarted=OneShotReceiver(ledger)
        self.assertEqual(restarted.consume(self.snapshot,self.now),(False,'already_consumed'))


if __name__=='__main__': unittest.main()
