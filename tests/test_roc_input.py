import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'scripts/evaluate_roc.py'
spec=importlib.util.spec_from_file_location('roc_input',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class RocInputTests(unittest.TestCase):
    def write(self,rows):
        f=Path(self.tmp.name)/'test.csv'
        with f.open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=['pair_id','session_id','user_id','split','mode','y_true','score']);w.writeheader();w.writerows(rows)
        return f

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        # Explicit synthetic input-validation fixture, not a biometric dataset.
        self.rows=[dict(pair_id='1',session_id='s1',user_id='A',split='test',mode='color',y_true='1',score='.6'),
                   dict(pair_id='2',session_id='s2',user_id='B',split='test',mode='color',y_true='0',score='.2')]

    def test_requires_both_classes(self):
        with self.assertRaises(ValueError):module.read_scores(self.write(self.rows[:1]),'test')

    def test_blocks_session_leakage(self):
        self.rows.append(dict(self.rows[0],pair_id='3',split='calibration'))
        with self.assertRaises(ValueError):module.read_scores(self.write(self.rows),'test')

    def test_blocks_nonfinite_scores(self):
        self.rows[0]['score']='nan'
        with self.assertRaises(ValueError):module.read_scores(self.write(self.rows),'test')


if __name__=='__main__':unittest.main()
