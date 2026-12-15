"""Fixed-topology periodic Becke primal, VJP and Hessian-vector contraction.

The mixed reverse contracts directly to point and atom bars, including the
incoming scalar cotangent bar. Every image retains its primary atom owner.
The exact nearest-image policy is selected by the caller, never pruned here.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _log_switch(mu, adjustment, active):
    s = mu + adjustment*(1.-mu*mu)
    d = 1.-2.*adjustment*mu
    dd = -2.*adjustment
    for _ in tl.static_range(3):
        fp = 1.5*(1.-s*s)
        dd = fp*dd - 3.*s*d*d
        d = fp*d
        s = .5*s*(3.-s*s)
    f = tl.where(active, .5*(1.-s), 1.)
    valid = active & (f > 1.e-30)
    inv = 1./tl.where(valid, f, 1.)
    lp = tl.where(valid, -.5*d*inv, 0.)
    lpp = tl.where(valid, -.5*dd*inv-lp*lp, 0.)
    return libdevice.log(tl.maximum(f, 1.e-30)), lp, lpp


@triton.jit
def _geometry(px, py, pz, cx, cy, cz, dx, dy, dz):
    x, y, z = px-cx, py-cy, pz-cz
    r = tl.sqrt(x*x+y*y+z*z)
    inv = 1./tl.maximum(r, 1.e-30)
    ux, uy, uz = x*inv, y*inv, z*inv
    dot = ux*dx+uy*dy+uz*dz
    return r, ux, uy, uz, dot, (dx-ux*dot)*inv, (dy-uy*dot)*inv, (dz-uz*dot)*inv


@triton.jit
def _becke_kernel(P, C, ATOM, A, NORMAL, VALUE, SEED, HP, HC, PB, CB, SB,
                   N: tl.constexpr, K: tl.constexpr, WIDTH: tl.constexpr, MODE: tl.constexpr):
    g = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    valid = lane<K
    atom = tl.load(ATOM+g*K+lane, valid, 0)
    cx = tl.load(C+(g*K+lane)*3, valid, 0.)
    cy = tl.load(C+(g*K+lane)*3+1, valid, 0.)
    cz = tl.load(C+(g*K+lane)*3+2, valid, 0.)
    px, py, pz = tl.load(P+g*3), tl.load(P+g*3+1), tl.load(P+g*3+2)
    if MODE == 2:
        hx, hy, hz = tl.load(HP+g*3), tl.load(HP+g*3+1), tl.load(HP+g*3+2)
        cdx = tl.load(HC+atom*3, valid, 0.)
        cdy = tl.load(HC+atom*3+1, valid, 0.)
        cdz = tl.load(HC+atom*3+2, valid, 0.)
    else:
        hx, hy, hz = 0., 0., 0.
        cdx, cdy, cdz = cx*0., cy*0., cz*0.
    r, ux, uy, uz, rd, udx, udy, udz = _geometry(px,py,pz,cx,cy,cz,hx-cdx,hy-cdy,hz-cdz)
    logs, dots = r*0., r*0.
    if MODE != 1:
        for j in range(K):
            jx, jy, jz = tl.load(C+(g*K+j)*3), tl.load(C+(g*K+j)*3+1), tl.load(C+(g*K+j)*3+2)
            ja = tl.load(ATOM+g*K+j)
            if MODE == 2:
                jdx, jdy, jdz = tl.load(HC+ja*3), tl.load(HC+ja*3+1), tl.load(HC+ja*3+2)
            else:
                jdx, jdy, jdz = 0., 0., 0.
            rj, ujx, ujy, ujz, rjd, _, _, _ = _geometry(px,py,pz,jx,jy,jz,hx-jdx,hy-jdy,hz-jdz)
            ex, ey, ez = cx-jx, cy-jy, cz-jz
            rij = tl.sqrt(ex*ex+ey*ey+ez*ez)
            active = valid & (lane!=j)
            inv = 1./tl.where(active, tl.maximum(rij, 1.e-30), 1.)
            mu = (r-rj)*inv
            adj = tl.load(A+atom*N+ja, active, 0.)
            log, lp, _ = _log_switch(mu, adj, active)
            logs += tl.where(active, log, 0.)
            if MODE == 2:
                rijd = (ex*(cdx-jdx)+ey*(cdy-jdy)+ez*(cdz-jdz))*inv
                mud = (rd-rjd-mu*rijd)*inv
                dots += lp*mud
    if MODE == 0:
        logs = tl.where(valid, logs, -1.e30)
        probability = tl.where(valid, libdevice.exp(logs-tl.max(logs,0)), 0.)
        probability /= tl.sum(probability,0)
        tl.store(NORMAL+g*K+lane, probability, valid)
        tl.store(VALUE+g, tl.sum(tl.where(lane==0,probability,0.),0))
    else:
        probability = tl.load(NORMAL+g*K+lane, valid, 0.)
        p0 = tl.sum(tl.where(lane==0,probability,0.),0)
        seed = tl.load(SEED+g)
        delta = tl.where(lane==0, 1., 0.)
        coeff = seed*p0*(delta-probability)
        if MODE == 2:
            mean = tl.sum(probability*dots,0)
            pd = probability*(dots-mean)
            p0d = tl.sum(tl.where(lane==0,pd,0.),0)
            coeff_dot = seed*(p0d*(delta-probability)-p0*pd)
            tl.store(SB+g, p0d)
        fx, fy, fz = r*0., r*0., r*0.
        cfx, cfy, cfz = r*0., r*0., r*0.
        for j in range(K):
            jx, jy, jz = tl.load(C+(g*K+j)*3), tl.load(C+(g*K+j)*3+1), tl.load(C+(g*K+j)*3+2)
            ja = tl.load(ATOM+g*K+j)
            if MODE == 2:
                jdx, jdy, jdz = tl.load(HC+ja*3), tl.load(HC+ja*3+1), tl.load(HC+ja*3+2)
            else:
                jdx, jdy, jdz = 0., 0., 0.
            rj, ujx, ujy, ujz, rjd, ujdx, ujdy, ujdz = _geometry(px,py,pz,jx,jy,jz,hx-jdx,hy-jdy,hz-jdz)
            ex, ey, ez = cx-jx, cy-jy, cz-jz
            rij = tl.sqrt(ex*ex+ey*ey+ez*ez)
            active = valid & (lane!=j)
            inv = 1./tl.where(active, tl.maximum(rij, 1.e-30), 1.)
            ex, ey, ez = ex*inv, ey*inv, ez*inv
            mu = (r-rj)*inv
            adj = tl.load(A+atom*N+ja, active, 0.)
            _, lp, lpp = _log_switch(mu, adj, active)
            b = coeff*lp
            gpx, gpy, gpz = (ux-ujx)*inv, (uy-ujy)*inv, (uz-ujz)*inv
            gix, giy, giz = -(ux+mu*ex)*inv, -(uy+mu*ey)*inv, -(uz+mu*ez)*inv
            gjx, gjy, gjz = (ujx+mu*ex)*inv, (ujy+mu*ey)*inv, (ujz+mu*ez)*inv
            if MODE == 2:
                rijd = ex*(cdx-jdx)+ey*(cdy-jdy)+ez*(cdz-jdz)
                mud = (rd-rjd-mu*rijd)*inv
                edx = (cdx-jdx-ex*rijd)*inv
                edy = (cdy-jdy-ey*rijd)*inv
                edz = (cdz-jdz-ez*rijd)*inv
                bd = coeff_dot*lp+coeff*lpp*mud
                fx += bd*gpx+b*((udx-ujdx)*inv-gpx*rijd*inv)
                fy += bd*gpy+b*((udy-ujdy)*inv-gpy*rijd*inv)
                fz += bd*gpz+b*((udz-ujdz)*inv-gpz*rijd*inv)
                ix = bd*gix+b*(-(udx+mud*ex+mu*edx)*inv-gix*rijd*inv)
                iy = bd*giy+b*(-(udy+mud*ey+mu*edy)*inv-giy*rijd*inv)
                iz = bd*giz+b*(-(udz+mud*ez+mu*edz)*inv-giz*rijd*inv)
                jfx = bd*gjx+b*((ujdx+mud*ex+mu*edx)*inv-gjx*rijd*inv)
                jfy = bd*gjy+b*((ujdy+mud*ey+mu*edy)*inv-gjy*rijd*inv)
                jfz = bd*gjz+b*((ujdz+mud*ez+mu*edz)*inv-gjz*rijd*inv)
            else:
                fx += b*gpx
                fy += b*gpy
                fz += b*gpz
                ix, iy, iz = b*gix, b*giy, b*giz
                jfx, jfy, jfz = b*gjx, b*gjy, b*gjz
            cfx += ix + tl.where(lane==j,tl.sum(jfx,0),0.)
            cfy += iy + tl.where(lane==j,tl.sum(jfy,0),0.)
            cfz += iz + tl.where(lane==j,tl.sum(jfz,0),0.)
        tl.store(PB+g*3,tl.sum(fx,0))
        tl.store(PB+g*3+1,tl.sum(fy,0))
        tl.store(PB+g*3+2,tl.sum(fz,0))
        tl.store(CB+(g*K+lane)*3,cfx,valid)
        tl.store(CB+(g*K+lane)*3+1,cfy,valid)
        tl.store(CB+(g*K+lane)*3+2,cfz,valid)


def _launch(points, centers, local, atoms, a_matrix, normalized=None, seed=None, direction=None):
    mode = 0 if seed is None else 1 if direction is None else 2
    count, width = atoms.shape
    values = points.new_empty(count)
    normalized = points.new_empty(count, width) if normalized is None else normalized
    # Primal evaluation never writes force buffers. In particular, do not
    # allocate an unused G x candidates x 3 temporary for every forward.
    pb, cb = ((points, local) if mode == 0 else
              (torch.empty_like(points), torch.empty_like(local)))
    hp, hc = (points, centers) if direction is None else direction
    _becke_kernel[(count,)](points, local, atoms, a_matrix, normalized, values,
        values if seed is None else seed, hp, hc, pb, cb, values,
        len(centers), width, triton.next_power_of_2(width), mode,
        num_warps=4 if width>=64 else 1, enable_fp_fusion=False)
    if mode == 0:
        return values, normalized
    atom_bar = torch.zeros_like(centers).index_add_(0, atoms.flatten(), cb.reshape(-1,3))
    return (pb, atom_bar) if mode == 1 else (pb, atom_bar, values)


class _VJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, centers, local, atoms, a_matrix, normalized, seed):
        ctx.save_for_backward(points, centers, local, atoms, a_matrix, normalized, seed)
        return _launch(points, centers, local, atoms, a_matrix, normalized, seed)

    @staticmethod
    def backward(ctx, hp, hc):
        if torch.is_grad_enabled():
            raise RuntimeError('Periodic Becke mixed CUDA supports second derivatives only')
        inputs = ctx.saved_tensors
        direction = tuple(torch.zeros_like(v) if d is None else d.contiguous()
                          for v,d in zip(inputs[:2],(hp,hc),strict=True))
        pb, cb, sb = _launch(*inputs, direction=direction)
        return pb, cb, None, None, None, None, sb


class _Value(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, centers, local, atoms, a_matrix):
        value, normalized = _launch(points, centers, local, atoms, a_matrix)
        ctx.save_for_backward(points, centers, local, atoms, a_matrix, normalized)
        return value

    @staticmethod
    def backward(ctx, seed):
        pb, cb = _VJP.apply(*ctx.saved_tensors, seed.contiguous())
        return pb, cb, None, None, None


def periodic_becke_mixed_cuda(points, centers, local_centers, atoms, a_matrix):
    """``local_centers`` must equal centers[atoms] plus fixed lattice shifts.

    This explicit affine image map is contracted in the custom reverse, so
    its preconstructed input is detached to avoid double-counting centers.
    """
    if any(not v.is_cuda or v.dtype != torch.float64 or v.device != points.device
           for v in (points, centers, local_centers, a_matrix)):
        raise ValueError('Periodic Becke mixed CUDA currently requires FP64 CUDA')
    if a_matrix.requires_grad:
        raise ValueError('Periodic Becke adjustment coefficients must be fixed')
    if (points.ndim != 2 or points.shape[1] != 3 or centers.ndim != 2 or
            centers.shape[1] != 3 or atoms.ndim != 2 or len(atoms) != len(points) or
            local_centers.shape != (*atoms.shape, 3) or
            a_matrix.shape != (len(centers), len(centers)) or
            not len(points) or not atoms.shape[1] or atoms.dtype != torch.int64 or
            atoms.device != points.device):
        raise ValueError('Invalid periodic Becke point/image topology shapes')
    return _Value.apply(points.contiguous(), centers.contiguous(),
                        local_centers.detach().contiguous(), atoms.contiguous(), a_matrix.contiguous())
