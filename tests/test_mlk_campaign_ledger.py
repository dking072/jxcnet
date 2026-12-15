import json
from pathlib import Path
import pytest


def test_campaign_ledger_has_no_shadowed_status_keys():
    path = Path(__file__).resolve().parents[1]/'runs/audits/mlk_no_solver_campaign_20260914/ledger.json'
    if not path.is_file():
        pytest.skip('local campaign ledger is not distributed with the package')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            assert key not in result, f'duplicate ledger key: {key}'
            result[key] = value
        return result
    data = json.loads(path.read_text(), object_pairs_hook=unique)
    assert data['schema'] == 'mlk-no-solver-campaign-ledger-v1'
