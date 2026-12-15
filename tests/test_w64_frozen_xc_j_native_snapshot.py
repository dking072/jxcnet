"""Numerical snapshot regression; run only on an allocated worker."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest


class WrappedParameterSnapshotTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SLURM_JOB_ID', '').isdigit(),
                         'numerical regression requires an allocated worker')
    def test_portable_state_keys_differ_but_snapshot_and_restore_are_exact(self):
        sys.path.insert(0, os.environ['AUTHORITY_CODE_ROOT'])
        import torch
        from model.pbe_operator.bounded_equiformer import _BoundedBlock

        path = Path(os.environ['NATIVE_SNAPSHOT_AUDITOR'])
        spec = importlib.util.spec_from_file_location('snapshot_auditor', path)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4),
                                    _BoundedBlock(torch.nn.Linear(4, 2)))
        named = list(model.named_parameters())
        saved = {name: value.detach().clone() for name, value in model.state_dict().items()}
        self.assertIn('1.block.weight', dict(named))
        self.assertIn('1.weight', saved)
        self.assertNotIn('1.block.weight', saved)
        snapshot = audit.parameter_vector(named)
        expected = torch.cat([p.detach().flatten() for _, p in named]).double()
        self.assertTrue(torch.equal(snapshot, expected))
        with torch.no_grad():
            for _, p in named:
                p.add_(.25)
        changed = audit.parameter_vector(named)
        self.assertFalse(torch.equal(snapshot, changed))
        model.load_state_dict(saved, strict=True)
        self.assertTrue(torch.equal(snapshot, audit.parameter_vector(named)))
        self.assertTrue(all(torch.equal(model.state_dict()[name], value)
                            for name, value in saved.items()))


if __name__ == '__main__':
    unittest.main()
