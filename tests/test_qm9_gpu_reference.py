import numpy as np
from scripts.qm9_gpu_reference_authority import polarized_reference_force


def test_polarization_matches_reference_scalar_derivative():
    rng=np.random.default_rng(123)
    p=rng.normal(size=(4,4));p=(p+p.T)/2
    ref=rng.normal(size=(4,4));ref=(ref+ref.T)/2
    derivative=rng.normal(size=(6,16,16))
    derivative=(derivative+derivative.transpose(0,2,1))/2
    def force(dm):
        return -.5*np.einsum("i,xij,j->x",dm.ravel(),derivative,dm.ravel())
    expected=-np.einsum("i,xij,j->x",(p-.5*ref).ravel(),derivative,ref.ravel())
    np.testing.assert_allclose(polarized_reference_force(force,p,ref),expected,rtol=1e-12,atol=1e-12)
