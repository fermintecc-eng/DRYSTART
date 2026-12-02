import importlib.util
import unittest
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'scripts/evaluate_trials.py'
spec=importlib.util.spec_from_file_location('trial_metrics',path)
metrics=importlib.util.module_from_spec(spec); spec.loader.exec_module(metrics)


class MetricsTests(unittest.TestCase):
    def test_unknown_denominator_and_camera_failure_are_separate(self):
        # Synthetic unit-test fixture; never an experimental result.
        rows=[{'tipo':'registrado','esperado':'A','detectado':'A','resultado':'autorizado','tiempo_s':'1.1'},
              {'tipo':'registrado','esperado':'A','detectado':'desconocido','resultado':'falla','error':'falla_camara'},
              {'tipo':'desconocido','resultado':'denegado'},
              {'tipo':'foto','resultado':'autorizado'}]
        m=metrics.evaluate(rows)
        self.assertEqual(m['availability'],3/4)
        self.assertEqual(m['genuine']['success_including_camera_failures'],1/2)
        self.assertEqual(m['unknown']['FAR'],0)
        self.assertEqual(m['attacks']['foto']['observed_attack_acceptance'],1)
        self.assertEqual(m['confusion_system_binary']['TN'],1)

    def test_no_unknown_is_unknown_far(self):
        m=metrics.evaluate([{'tipo':'registrado','esperado':'A','detectado':'A','resultado':'autorizado'}])
        self.assertIsNone(m['unknown']['FAR'])

    def test_unknown_labels_rejected(self):
        with self.assertRaises(ValueError): metrics.evaluate([{'tipo':'inventado'}])


if __name__=='__main__': unittest.main()
