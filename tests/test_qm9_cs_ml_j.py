import pytest
import torch

from scripts.qm9_cs_ml_j import calibration_scales


def test_cached_frozen_component_gives_exact_joint_loss_parameter_gradient():
    theta = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
    p = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    r = torch.tensor(.9, dtype=torch.float64, requires_grad=True)
    j = theta*p*p*r
    xc = .2*p*r*r
    v, dr = torch.autograd.grad(j+xc, (p, r), create_graph=True)
    full_loss = (v-1.2).square()+(-dr+.5).square()
    full_gradient = torch.autograd.grad(full_loss, theta, retain_graph=True)[0]
    vj, drj = torch.autograd.grad(j, (p, r), create_graph=True)
    vxc, drxc = torch.autograd.grad(xc, (p, r))
    # Frozen XC errors are independent of J parameters, not of R or P in
    # production. Detaching here is valid only for this teacher-density loss.
    cached_loss = (vj+(vxc-1.2).detach()).square()+(-drj+(-drxc+.5).detach()).square()
    cached_gradient = torch.autograd.grad(cached_loss, theta)[0]
    torch.testing.assert_close(cached_gradient, full_gradient)


def test_calibration_complete_irrep_norm_and_species_coverage():
    counts = torch.zeros(119, dtype=torch.float64)
    counts[1], counts[6] = 2., 1.
    values = torch.zeros(119, 3, dtype=torch.float64)
    values[1] = torch.tensor([8., 18., 32.])
    values[6] = torch.tensor([1., 4., 9.])
    scales = calibration_scales([values], counts, [1, 6])
    torch.testing.assert_close(scales[0][1], torch.tensor([2., 3., 4.], dtype=torch.float64))
    torch.testing.assert_close(scales[0][6], torch.tensor([1., 2., 3.], dtype=torch.float64))
    with pytest.raises(ValueError, match="every supported species"):
        calibration_scales([values], counts, [1, 6, 7])
    with pytest.raises(ValueError, match="nonfinite"):
        calibration_scales([values*float("nan")], counts, [1, 6])


