"""Real Wigner matrices from Cartesian harmonic polynomials, without Euler poles.

A fixed sphere rule integrates products through degree 2*lmax exactly.
Projection of Y_l(R u) onto Y_l(u) therefore gives D_l(R), not a fitted
angular approximation. Constants are independent of geometry/checkpoints.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from e3nn import o3

_DEVICE_RULES = {}


@lru_cache(maxsize=13)
def _sphere_rule(lmax):
    if not isinstance(lmax,int) or not 0<=lmax<=12:
        raise ValueError('Cartesian Wigner supports integer lmax=0..12')
    polar, weights = np.polynomial.legendre.leggauss(lmax+1)
    azimuth = np.arange(2*lmax+1)*2*np.pi/(2*lmax+1)
    transverse=np.sqrt(1-polar**2)[:,None]
    x=np.broadcast_to(transverse*np.cos(azimuth), (lmax+1,2*lmax+1))
    y=np.broadcast_to(polar[:,None],x.shape)
    z=transverse*np.sin(azimuth)
    points=torch.from_numpy(np.stack((x,y,z),axis=-1).reshape(-1,3).copy())
    mass=torch.from_numpy(np.broadcast_to(weights[:,None]/(2*(2*lmax+1)),x.shape).reshape(-1).copy())
    basis=o3.spherical_harmonics(list(range(lmax+1)),points,normalize=False,normalization='component')
    return points, mass[:,None]*basis


def cartesian_wigner_blocks(rotation, lmax):
    if rotation.ndim!=3 or rotation.shape[-2:]!=(3,3):
        raise ValueError('rotation must have shape [batch,3,3]')
    key=(lmax,rotation.device.type,rotation.device.index,rotation.dtype)
    cached=_DEVICE_RULES.get(key)
    if cached is None:
        if rotation.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('warm Cartesian Wigner constants before CUDA graph capture')
        cached=tuple(t.to(device=rotation.device,dtype=rotation.dtype) for t in _sphere_rule(lmax))
        _DEVICE_RULES[key]=cached
    points, weighted_basis=cached
    rotated=torch.einsum('bij,qj->bqi',rotation,points)
    harmonics=o3.spherical_harmonics(list(range(lmax+1)),rotated,normalize=False,normalization='component')
    return tuple(torch.einsum('bqi,qj->bij',harmonics[...,l*l:(l+1)**2],
        weighted_basis[:,l*l:(l+1)**2]) for l in range(lmax+1))


def cartesian_wigner_matrix(rotation,start_lmax,end_lmax):
    if not 0<=start_lmax<=end_lmax:
        raise ValueError('invalid angular block interval')
    blocks=cartesian_wigner_blocks(rotation,end_lmax)[start_lmax:]
    size=(end_lmax+1)**2-start_lmax**2
    result=rotation.new_zeros(rotation.shape[0],size,size)
    offset=0
    for block in blocks:
        width=block.shape[-1]
        result[:,offset:offset+width,offset:offset+width]=block
        offset+=width
    return result
