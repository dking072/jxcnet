import numpy as np

from scripts.w64_records import load_record


def test_selective_training_fields_keep_periodic_coordinate_convention(tmp_path):
    path = tmp_path/'frame.npz'
    cell = np.array([[8., 0., 0.], [.4, 9., 0.], [.2, .3, 10.]])
    fractional = np.array([[1.2, -.3, .5], [-.1, 2.4, 1.2]])
    np.savez_compressed(path, positions_angstrom=fractional@cell, cell_angstrom=cell,
                        density_matrix=np.eye(3), unused_dense_operator=np.ones((10,10)))
    full = load_record(path)
    selected = load_record(path, fields=('density_matrix',))
    assert 'unused_dense_operator' not in selected
    for key in selected:
        np.testing.assert_array_equal(selected[key], full[key])
