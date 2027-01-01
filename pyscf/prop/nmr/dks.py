#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

'''
Dirac-Kohn-Sham NMR shielding for closed shells. EXPERIMENTAL.

LDA, GGA and meta-GGA functionals with global or range-separated exact
exchange; restricted kinetic balance (RKB) or restricted magnetic balance
(RMB), with a common gauge origin or London orbitals.

For a closed-shell (time-reversal symmetric) reference and a magnetic
perturbation

* the first-order charge density vanishes, so there is no Coulomb and no
  singlet kernel response;
* the zeroth-order spin density vanishes, so each Cartesian component of
  the first-order spin density m_i sees the collinear triplet kernel,

      E_xc^(2) = 1/2 sum_i sum_pq int d_p m_i K_pq d_q m_i,
      K = d^2 e_xc / ds^2 at s = 0,  p, q in {1, x, y, z},

  with no coupling between the components. This equals the
  multicollinear kernel at zero spin density (tested against mcfun).

Field-dependent basis functions (per unit field along b, R_k the centre
of function k, rho_k = r - R_k with London orbitals and r - G otherwise)

      Phi_k^(b) = -(i/2) (R_k x r)_b Phi_k                 London, L and S
                + (0, (1/4c) sigma.(e_b x rho_k) chi_k)    RMB, S only

add two exchange-correlation terms to the first-order Fock matrix:

      V^pot_kl = int v_xc (Phi_k^(b)+ Phi_l + Phi_k^+ Phi_l^(b))
                 (and the gradient part for GGA),
      V^ker_kl = sum_i int (K m_i^expl) Phi_k^+ Omega_i Phi_l,
      m_i^expl = 2 Re Tr[Omega_i Phi^(b) D0 Phi^+],

the second being the kernel acting on the spin density that the basis
derivatives create from the unperturbed density matrix.

Meta-GGA functionals depend on tau = 1/2 sum_p |d_p psi|^2 (large and
small components), which is not gauge invariant in a magnetic field. The
attribute tau_gauge selects the generalization:

    'dobson'  tau(pi) - |j(pi)|^2 / 2n  with pi = p + A and the current
              density j(pi) = Re psi^+ pi psi, which adds the response of
              the current density (default),
    'ms'      tau(pi) = 1/2 sum_p |pi_p psi|^2 (Maximoff and Scuseria),
    'none'    the field-free tau. Depends on the gauge; for tests only.

A is the vector potential of the external field only. Its derivatives
enter through D_p Phi^(b) = d_p Phi^(b) + i A_p^(b) Phi. For the total
density, tau(pi) - |j(pi)|^2/2n = tau - |j_p|^2/2n with the canonical
(paramagnetic) current j_p: no vector potential is left, neither that of
the field nor that of the nuclear moments, and 'dobson' needs only the
kernel -(v_tau/n) j_p.j_p. With 'ms' the vector potential of the nuclear
moments in tau is left out, as in the non-relativistic implementations.
In both cases the tau of the spin density is 1/2 (pi psi)^+ Omega (pi psi)
with the external A and no current correction; with spin-orbit coupling it
contains A.j_s, j_s the spin current of the ground state.

The spin density is m_i = psi^+ beta Sigma_i psi by default, as in
PySCF's DKS ground state. spin_density='sigma' uses psi^+ Sigma_i psi,
the default of DIRAC. The two differ in the sign of the small-component
part and give different shieldings.
'''

from concurrent.futures import ThreadPoolExecutor

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.dft import dks as dks_scf
from pyscf.dft import r_numint, xc_deriv
from pyscf.dft.numint import _dot_ao_ao, _dot_ao_dm, _scale_ao
from pyscf.prop.nmr import dhf as dhf_nmr
from pyscf.prop.nmr import dks_orbital

SPIN_DENSITIES = ('betasigma', 'sigma')
TAU_GAUGES = ('dobson', 'ms', 'none')


def _spin_sign(spin_density):
    if spin_density not in SPIN_DENSITIES:
        raise ValueError("spin_density must be 'betasigma' or 'sigma'")
    return -1 if spin_density == 'betasigma' else 1


def _check_tau_gauge(tau_gauge):
    if tau_gauge not in TAU_GAUGES:
        raise ValueError("tau_gauge must be 'dobson', 'ms' or 'none'")


def _xc_type(mf):
    '''Type of the semilocal part (LDA, GGA, MGGA or HF), the fraction hyb of
    full-range exact exchange and, for range-separated hybrids,
    lr_exchange = (factor, omega) of the long-range exchange with the
    operator erf(omega r12)/r12, else None. The exchange matrix is
    hyb K + factor K_lr, as in the ground state (pyscf.dft.gks.get_veff).
    Everything else is rejected.'''
    ni = mf._numint
    if mf.do_nlc():
        raise NotImplementedError('DKS shielding with a nonlocal correlation functional')
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    lr_exchange = None
    if abs(omega) > 1e-10 and abs(alpha - hyb) > 1e-10:
        lr_exchange = (alpha - hyb, omega)
    xctype = ni._xc_type(mf.xc)
    if xctype not in ('LDA', 'GGA', 'MGGA', 'HF'):
        raise NotImplementedError('DKS shielding with functional %s' % mf.xc)
    return xctype, hyb, lr_exchange


def _check_method(mf):
    if not isinstance(mf, dks_scf.KohnShamDFT):
        raise TypeError('nmr.DKS requires a Dirac-Kohn-Sham reference')
    dhf_nmr._check_hamiltonian(mf)
    _xc_type(mf)


def closed_shell_kernel(ni, mol, grids, xc_code, dm0, max_memory=2000,
                        with_vxc=False):
    '''Triplet kernel d^2 e_xc / ds^2 at zero spin density on the grid.

    Returns an array of shape (nvar, nvar, ngrids), nvar = 1 (LDA), 4
    (GGA; value and gradient of the spin density) or 5 (meta-GGA; plus
    its tau), or None if the functional has no semilocal part.
    '''
    xctype = ni._xc_type(xc_code)
    if xctype == 'HF':
        return (None, None) if with_vxc else None
    if xctype not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError('closed-shell kernel for %s' % xctype)
    ao_deriv = 0 if xctype == 'LDA' else 1
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dm0, hermi=1)
    rho = []
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, nao, ao_deriv, max_memory, with_s=True):
        rho.append(make_rho(0, ao, mask, xctype))
    rho = numpy.concatenate(rho, axis=-1)
    # Time-reversal symmetry: the spin density is zero up to SCF noise.
    rho[1:4] = 0
    col = ni.copy()
    col.collinear = 'col'
    vxc, fxc = col.eval_xc_eff(xc_code, rho, deriv=2, xctype=xctype)[1:3]
    # (up, down) -> (total, spin); keep the spin-spin block.
    kern = numpy.array(xc_deriv.ud2ts(fxc)[1,:,1,:], order='C')
    if with_vxc:
        # d e_xc / d(n, grad n, tau), shape (nvar, ngrids)
        return numpy.array(xc_deriv.ud2ts(vxc)[0], order='C'), kern
    return kern


def kernel_response(ni, mol, grids, xc_code, kern, dms,
                    spin_density='betasigma', max_memory=2000):
    '''Kernel matrices sum_i int (K m_i[dm]) Phi^+ Omega_i Phi for
    Hermitian four-component density matrices dms.'''
    sgn = _spin_sign(spin_density)
    xctype = ni._xc_type(xc_code)
    dms = numpy.asarray(dms)
    dms = dms.reshape(-1, *dms.shape[-2:])
    n2c = mol.nao_2c()
    n4c = n2c * 2
    vmat = numpy.zeros((len(dms), n4c, n4c), dtype=numpy.complex128)
    if kern is None:
        return vmat
    # The hermi=1 branch of _mcol_gga_vxc_mat (PySCF 2.15) has only one of the
    # two gradient terms of the alpha-beta block, twice. That adds a
    # time-even matrix to the time-odd kernel matrix. hermi=0 is complete.
    if xctype == 'LDA':
        fmat, ao_deriv, hermi = r_numint._mcol_lda_vxc_mat, 0, 1
    elif xctype == 'MGGA':
        fmat, ao_deriv, hermi = r_numint._mcol_mgga_vxc_mat, 1, 0
    else:
        fmat, ao_deriv, hermi = r_numint._mcol_gga_vxc_mat, 1, 0
    c1 = .5 / lib.param.LIGHT_SPEED
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_2c()
    dmll = [numpy.array(dm[:n2c,:n2c], order='C') for dm in dms]
    dmss = [numpy.array(dm[n2c:,n2c:], order='C') for dm in dms]
    matll = numpy.zeros((len(dms), n2c, n2c), dtype=numpy.complex128)
    matss = numpy.zeros_like(matll)
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, n4c, ao_deriv, max_memory, with_s=True):
        p0, p1 = p1, p1 + weight.size
        k = kern[:,:,p0:p1]
        for i in range(len(dms)):
            rl = r_numint._eval_rho_2c(mol, ao[:2], dmll[i], mask, xctype, 1)
            rs = r_numint._eval_rho_2c(mol, ao[2:], dmss[i], mask, xctype, 1)
            m = rl[1:4] + sgn * c1**2 * rs[1:4]
            v1 = numpy.zeros((4, k.shape[0], weight.size))
            if xctype == 'LDA':
                v1[1:4,0] = k[0,0] * m
            else:
                v1[1:4] = numpy.einsum('ixg,xyg->iyg', m, k)
            # on_LL=False flips the sign of the spin potential (beta Sigma).
            matll[i] += fmat(mol, ao[:2], weight, None, v1, mask, shls_slice,
                             ao_loc, hermi, True)
            matss[i] += fmat(mol, ao[2:], weight, None, v1, mask, shls_slice,
                             ao_loc, hermi, sgn > 0)
    if hermi:
        matll = matll + matll.conj().transpose(0, 2, 1)
        matss = matss + matss.conj().transpose(0, 2, 1)
    vmat[:,:n2c,:n2c] = matll
    vmat[:,n2c:,n2c:] = matss * c1**2
    return vmat


def current_kernel(ni, mol, grids, xc_code, dm0, vxc, max_memory=2000):
    '''-v_tau/n on the grid: second derivative of the exchange-correlation
    energy with respect to the current density, from tau - |j|^2/2n.'''
    n = ni.get_rho(mol, dm0, grids, max_memory)
    out = numpy.zeros_like(n)
    ok = n > 1e-12
    out[ok] = -vxc[4,ok] / n[ok]
    return out


def _current(bra, ket, dm):
    '''Im sum_kl dm_lk bra_k^+ (d_p ket_l), p = x, y, z.'''
    bra0 = bra[:,0] @ dm.conj().T
    return numpy.array([numpy.einsum('sgk,sgk->g', bra0.conj(), ket[:,p]).imag
                        for p in range(1, 4)])


def _current_mat(mol, ao, a, mask, shls_slice, ao_loc):
    '''int a.j(Phi_k, Phi_l) without the Hermitian conjugate; a includes
    the weights.'''
    mat = 0
    for s in (0, 1):
        ket = numpy.einsum('pgk,pg->gk', ao[s,1:4], -.5j*a)
        mat = mat + _dot(mol, ao[s,0], ket, mask, shls_slice, ao_loc)
    return mat


def current_response(ni, mol, grids, kcur, dms, max_memory=2000):
    '''Matrices of int kcur j[dm].j_kl for Hermitian density matrices.'''
    dms = numpy.asarray(dms)
    dms = dms.reshape(-1, *dms.shape[-2:])
    n2c = mol.nao_2c()
    c1 = .5 / lib.param.LIGHT_SPEED
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_2c()
    vmat = numpy.zeros((len(dms), n2c*2, n2c*2), dtype=numpy.complex128)
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, n2c*2, 1, max_memory, with_s=True):
        p0, p1 = p1, p1 + weight.size
        for i, dm in enumerate(dms):
            j = _current(ao[:2], ao[:2], dm[:n2c,:n2c])
            j += _current(ao[2:], ao[2:], dm[n2c:,n2c:]) * c1**2
            a = j * kcur[p0:p1] * weight
            vmat[i,:n2c,:n2c] += _current_mat(mol, ao[:2], a, mask, shls_slice, ao_loc)
            vmat[i,n2c:,n2c:] += _current_mat(mol, ao[2:], a, mask, shls_slice,
                                              ao_loc) * c1**2
    return vmat + vmat.conj().transpose(0, 2, 1)


_EPS = numpy.zeros((3, 3, 3))
_EPS[0,1,2] = _EPS[1,2,0] = _EPS[2,0,1] = 1
_EPS[0,2,1] = _EPS[2,1,0] = _EPS[1,0,2] = -1


def _sigma_dot(a, chi):
    """(sigma.a) chi for a two-spinor chi = (chi_a, chi_b); a[..., 3]."""
    ca, cb = chi
    return numpy.array([a[...,2] * ca + (a[...,0] - 1j*a[...,1]) * cb,
                        (a[...,0] + 1j*a[...,1]) * ca - a[...,2] * cb])


_FIELD_AO_BLOCK = 256


def field_derivative_ao(mol, ao, coords, mb='RMB', gauge_orig=None):
    """Derivative of the basis spinors with respect to the magnetic field.

    ao is the output of RNumInt.eval_ao(..., with_s=True): (4, ngrids, n2c)
    or, with first derivatives, (4, 4, ngrids, n2c); the small components
    are sigma.p chi without the factor 1/2c. The result has a leading axis
    for the field direction and the same convention.
    """
    with_grad = ao.ndim == 4
    val = ao[:,0] if with_grad else ao
    n2c = val.shape[-1]
    centre = numpy.zeros((n2c, 3))
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_2c_by_atom()):
        centre[p0:p1] = mol.atom_coord(ia)
    out = numpy.zeros((3,) + ao.shape, dtype=numpy.complex128)
    # every grid point is independent: short blocks of points, which fit into
    # the cache, are shared among the threads
    def block(p0):
        points = slice(p0, p0 + _FIELD_AO_BLOCK)
        _field_derivative_block(out[...,points,:], ao[...,points,:], coords[points],
                                centre, mb, gauge_orig)
    with ThreadPoolExecutor(lib.num_threads()) as pool:
        list(pool.map(block, range(0, val.shape[-2], _FIELD_AO_BLOCK)))
    return out


def _field_derivative_block(out, ao, coords, centre, mb, gauge_orig):
    with_grad = ao.ndim == 4
    val = ao[:,0] if with_grad else ao
    london = gauge_orig is None
    if london:
        # -(i/2) (R_k x r)_b, the same phase on large and small functions
        f = -.5j * numpy.cross(centre[None,:,:], coords[:,None,:])
        # d_p (R x r)_b = eps_bqp R_q
        df = -.5j * numpy.einsum('bqp,kq->bpk', _EPS, centre)
        for b in range(3):
            if with_grad:
                out[b] = ao * f[:,:,b]
                for p in range(3):
                    out[b,:,1+p] += val * df[b,p]
            else:
                out[b] = val * f[:,:,b]
        rho = coords[:,None,:] - centre[None,:,:]
    else:
        rho = (coords - numpy.asarray(gauge_orig, dtype=float))[:,None,:]
    if dhf_nmr._balance(mb) == 'RMB':
        # physical small function (1/4c) sigma.(e_b x rho) chi, i.e.
        # (1/2) sigma.(e_b x rho) chi in units of 1/2c
        for b in range(3):
            eb = numpy.eye(3)[b]
            a = numpy.cross(eb, rho)
            if with_grad:
                out[b,2:,0] += .5 * _sigma_dot(a, val[:2])
                for p in range(3):
                    da = numpy.cross(eb, numpy.eye(3)[p])
                    out[b,2:,1+p] += .5 * (_sigma_dot(da, val[:2]) +
                                          _sigma_dot(a, ao[:2,1+p]))
            else:
                out[b,2:] += .5 * _sigma_dot(a, val[:2])


def _dot(mol, bra, ket, mask, shls_slice, ao_loc):
    return _dot_ao_ao(mol, numpy.asarray(bra, order='C'),
                      numpy.asarray(ket, order='C'), mask, shls_slice, ao_loc)


def _pair_mat0(mol, bra, ket, w, mask, shls_slice, ao_loc):
    """sum_g bra^+ (w0 + w.sigma) ket for two-spinors on the grid."""
    mat = _dot(mol, bra[0], ket[0] * (w[0] + w[3])[:,None], mask, shls_slice, ao_loc)
    mat += _dot(mol, bra[1], ket[1] * (w[0] - w[3])[:,None], mask, shls_slice, ao_loc)
    if w[1].any() or w[2].any():
        mat += _dot(mol, bra[0], ket[1] * (w[1] - 1j*w[2])[:,None], mask, shls_slice, ao_loc)
        mat += _dot(mol, bra[1], ket[0] * (w[1] + 1j*w[2])[:,None], mask, shls_slice, ao_loc)
    return mat


def _pair_mat(mol, bra, ket, w, mask, shls_slice, ao_loc):
    """Matrix of sum_p w[:,p] d_p (bra^+ O ket), O = (1, sigma).

    bra, ket: (2, ngrids, n) with w (4, 1, ngrids), or with gradients
    (2, 4, ngrids, n) and w (4, 4, ngrids). w (4, 5, ngrids) adds
    1/2 w[:,4] sum_p (d_p bra)^+ O (d_p ket).
    """
    if bra.ndim == 3:
        return _pair_mat0(mol, bra, ket, w[:,0], mask, shls_slice, ao_loc)
    mat = _pair_mat0(mol, bra[:,0], ket[:,0], w[:,0], mask, shls_slice, ao_loc)
    for p in range(1, 4):
        mat += _pair_mat0(mol, bra[:,p], ket[:,0], w[:,p], mask, shls_slice, ao_loc)
        mat += _pair_mat0(mol, bra[:,0], ket[:,p], w[:,p], mask, shls_slice, ao_loc)
        if w.shape[1] == 5:
            mat += _pair_mat0(mol, bra[:,p], ket[:,p], .5*w[:,4], mask, shls_slice, ao_loc)
    return mat


def _pair_rho0(bra, c):
    raa = numpy.einsum('gk,gk->g', bra[0].conj(), c[0])
    rab = numpy.einsum('gk,gk->g', bra[0].conj(), c[1])
    rba = numpy.einsum('gk,gk->g', bra[1].conj(), c[0])
    rbb = numpy.einsum('gk,gk->g', bra[1].conj(), c[1])
    return numpy.array([raa + rbb, rba + rab, (rba - rab) * 1j, raa - rbb])


def _pair_rho(bra, ket, dm, with_tau=False):
    """(n, m_x, m_y, m_z) and gradients of sum_kl dm_lk bra_k^+ O ket_l.

    Returns (4, 1, ngrids) or, with gradients, (4, 4, ngrids), complex.
    with_tau appends 1/2 sum_p (d_p bra)^+ O (d_p ket).
    """
    if bra.ndim == 3:
        return _pair_rho0(bra, ket @ dm)[:,None]
    c = ket @ dm
    rho = numpy.zeros((4, 5 if with_tau else 4, bra.shape[-2]),
                      dtype=numpy.complex128)
    rho[:,0] = _pair_rho0(bra[:,0], c[:,0])
    for p in range(1, 4):
        rho[:,p] = _pair_rho0(bra[:,p], c[:,0]) + _pair_rho0(bra[:,0], c[:,p])
        if with_tau:
            rho[:,4] += .5 * _pair_rho0(bra[:,p], c[:,p])
    return rho


def _density_factors(dm):
    """c, u with dm = c u^+ for a Hermitian matrix, without the null space:
    as many columns as occupied spinors for a ground state."""
    n, u = numpy.linalg.eigh(dm)
    keep = abs(n) > abs(n).max() * 1e-15
    u = u[:,keep]
    return u * n[keep], u


def _grid_spinors(mol, ao, c, mask, shls_slice, ao_loc):
    """ao (2, ncomp, ngrids, n) times c as (ncomp, 4, ncol, ngrids): the real
    and imaginary parts of the two spin components, as in dks_orbital."""
    c = numpy.asarray(c, order='C')
    out = numpy.empty((ao.shape[1], 4, c.shape[1], ao.shape[2]))
    for p in range(ao.shape[1]):
        for s in (0, 1):
            f = _dot_ao_dm(mol, ao[s,p], c, mask, shls_slice, ao_loc).T
            out[p,2*s] = f.real
            out[p,2*s+1] = f.imag
    return out


def _field_densities(bra, ket, with_tau, with_current):
    """2 Re bra^+ (1, sigma) ket with gradients and tau, shape (4, nvar,
    ngrids), and the current density Im(bra^+ d_p ket + ket^+ d_p bra)."""
    ncomp = bra.shape[0]
    def density(a, b):
        return numpy.vstack([dks_orbital._real_rho(a, b)[None],
                             dks_orbital._sigma_rho(a, b)])
    rho = numpy.zeros((4, 5 if with_tau else ncomp, bra.shape[-1]))
    rho[:,0] = 2 * density(bra[0], ket[0])
    for p in range(1, ncomp):
        rho[:,p] = 2 * (density(bra[p], ket[0]) + density(bra[0], ket[p]))
        if with_tau:
            rho[:,4] += density(bra[p], ket[p])
    j = None
    if with_current:
        j = numpy.array([dks_orbital._imag_rho(bra[0], ket[p]) -
                         dks_orbital._imag_rho(bra[p], ket[0]) for p in (1, 2, 3)])
    return rho, j


def _field_mat(mol, ao, ao1, w, wk, a, mask, shls_slice, ao_loc):
    """Matrix M with M + M^+ = V^pot + V^ker of one block of spinor functions:

    sum_p w_p d_p(Phi^+ Phi^(b) + h.c.) + sum_ip wk_ip d_p(Phi^+ sigma_i Phi)
    + int a.j(Phi, Phi) (current density, a may be None).

    ao and ao1 (2, ncomp, ngrids, n), w (nvar, ngrids), wk (3, nvar, ngrids),
    all with the quadrature weights. All terms with the same bra are summed
    before the matrix product.
    """
    ncomp = ao.shape[1]
    # weights of the kernel term: half of the value part, because of + h.c.
    wk = wk.copy()
    wk[:,0] *= .5
    wz = wk[2,:ncomp] + 0j
    wf = wk[0,:ncomp] - 1j*wk[1,:ncomp]   # a <- b
    wb = wk[0,:ncomp] + 1j*wk[1,:ncomp]   # b <- a
    cur = numpy.zeros_like(wz)
    if a is not None:
        cur[1:4] = -.5j * a
    mat = 0
    for s, (diag, flip) in enumerate(((wz + cur, wf), (-wz + cur, wb))):
        ket = _scale_ao(ao[s], diag)
        ket += _scale_ao(ao[1-s], flip)
        ket += _scale_ao(ao1[s], w[:ncomp] + 0j)
        mat = mat + _dot(mol, ao[s,0], ket, mask, shls_slice, ao_loc)
        if ncomp == 4:
            bra = _scale_ao(ao[s,1:4], w[1:4])
            mat += _dot(mol, bra, ao1[s,0], mask, shls_slice, ao_loc)
        if len(w) == 5:
            # tau: 1/2 sum_p (d_p Phi)^+ O (d_p Phi)
            sz = .25 * wk[2,4] * (1 - 2*s) + 0j
            sf = .25 * (wk[0,4] + 1j * (2*s - 1) * wk[1,4])
            for p in (1, 2, 3):
                ket = _scale_ao(ao[s,p], sz)
                ket += _scale_ao(ao[1-s,p], sf)
                ket += _scale_ao(ao1[s,p], .5 * w[4] + 0j)
                mat += _dot(mol, ao[s,p], ket, mask, shls_slice, ao_loc)
    return mat


def _explicit_blksize(grids, n2c, ncomp, max_memory):
    '''Grid points per block of explicit_xc_matrices for max_memory (MB).

    Complex numbers per grid point and basis function: 4*ncomp for the
    basis spinors, three times that for their field derivatives, and
    temporary products of the same size. The factors are measured: peak
    use was 7.9 (PBE) and 10.9 (LDA) times the basis spinors for H2O with
    uncontracted cc-pVDZ.
    '''
    blk = r_numint.BLKSIZE
    per_point = (9 if ncomp > 1 else 12) * 4 * ncomp * n2c * 16
    blksize = int(max_memory * 1e6 / (per_point * blk)) * blk
    return max(blk, min(blksize, (grids.weights.size + blk - 1) // blk * blk))


def explicit_xc_matrices(ni, mol, grids, xctype, vxc, kern, dm0, mb='RMB',
                         gauge_orig=None, spin_density='betasigma',
                         max_memory=2000, return_density=False,
                         tau_gauge='dobson', kcur=None):
    """Exchange-correlation terms of the field-dependent basis and of the
    vector potential in tau.

    vxc (nvar, ngrids) is d e_xc/d(n, grad n, tau) and kern (nvar, nvar,
    ngrids) the triplet kernel of the reference; kcur is the kernel of the
    current density (current_kernel), needed for tau_gauge 'dobson'.
    Returns V^pot + V^ker for the three field directions, shape
    (3, n4c, n4c).
    """
    sgn = _spin_sign(spin_density)
    n2c = mol.nao_2c()
    n4c = n2c * 2
    c1 = .5 / lib.param.LIGHT_SPEED
    ao_deriv = 0 if xctype == 'LDA' else 1
    mgga = xctype == 'MGGA'
    if mgga:
        _check_tau_gauge(tau_gauge)
        if tau_gauge == 'dobson' and kcur is None:
            raise ValueError('tau_gauge dobson needs the kernel of the current density')
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_2c()
    ket0, bra0 = _density_factors(dm0)
    xll = numpy.zeros((3, n2c, n2c), dtype=numpy.complex128)
    xss = numpy.zeros_like(xll)
    density = []
    p1 = 0
    # block_loop sizes its blocks for the basis spinors alone; the field
    # derivatives need several times that
    blksize = _explicit_blksize(grids, n2c, 1 if xctype == 'LDA' else 4, max_memory)
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, n2c, ao_deriv, max_memory,
                             blksize=blksize, with_s=True):
        p0, p1 = p1, p1 + weight.size
        ao1 = field_derivative_ao(mol, ao, coords, mb, gauge_orig)
        if mgga and tau_gauge != 'none':
            # Gradients d_p + i A_p, A = (e_b x (r - G))/2. The phase of
            # London orbitals belongs to the gauge origin G = 0. Real
            # n and m keep their gradients.
            r = coords if gauge_orig is None else coords - numpy.asarray(gauge_orig, dtype=float)
            for b in range(3):
                a = .5 * numpy.cross(numpy.eye(3)[b], r)
                for p in range(3):
                    ao1[b,:,1+p] += 1j * a[:,p,None] * ao[:,0]
        w = vxc[:,p0:p1] * weight
        k = kern[:,:,p0:p1]
        dobson = mgga and tau_gauge == 'dobson'
        args = (mask, shls_slice, ao_loc)
        if not mgga and ao_deriv == 0:
            ao, ao1 = ao[:,None], ao1[:,:,None]
        psi_l = _grid_spinors(mol, ao[:2], bra0[:n2c], *args)
        psi_s = _grid_spinors(mol, ao[2:], bra0[n2c:], *args)
        for b in range(3):
            rl, jl = _field_densities(psi_l, _grid_spinors(mol, ao1[b,:2], ket0[:n2c], *args),
                                      mgga, dobson)
            rs, js = _field_densities(psi_s, _grid_spinors(mol, ao1[b,2:], ket0[n2c:], *args),
                                      mgga, dobson)
            rs *= c1**2
            m = rl[1:4] + sgn * rs[1:4]
            if return_density:
                density.append((b, rl[0] + rs[0], m))
            wk = lib.einsum('ixg,xyg->iyg', m, k) * weight
            a = (jl + js * c1**2) * kcur[p0:p1] * weight if dobson else None
            xll[b] += _field_mat(mol, ao[:2], ao1[b,:2], w, wk, a, *args)
            xss[b] += _field_mat(mol, ao[2:], ao1[b,2:], w, sgn * wk, a, *args)
    vmat = numpy.zeros((3, n4c, n4c), dtype=numpy.complex128)
    vmat[:,:n2c,:n2c] = xll + xll.conj().transpose(0, 2, 1)
    vmat[:,n2c:,n2c:] = (xss + xss.conj().transpose(0, 2, 1)) * c1**2
    if return_density:
        return vmat, density
    return vmat


def get_fock(nmrobj, dm0=None, gauge_orig=None):
    """First-order Fock matrix with respect to the magnetic field at fixed
    density matrix: one-electron and Coulomb terms, scaled exact exchange
    and the exchange-correlation terms of the field-dependent basis."""
    mf = nmrobj._scf
    nmrobj._check_method(mf)
    mol = nmrobj.mol
    if dm0 is None: dm0 = mf.make_rdm1()
    if gauge_orig is None: gauge_orig = nmrobj.gauge_orig
    log = logger.Logger(nmrobj.stdout, nmrobj.verbose)
    t0 = (logger.process_clock(), logger.perf_counter())
    mb = dhf_nmr._balance(nmrobj.mb)
    xctype, hyb, lr_exchange = _xc_type(mf)
    if mb == 'RMB':
        h1 = dhf_nmr.make_h10rmb(mol, dm0, gauge_orig, verbose=log, hyb=hyb,
                                 lr_exchange=lr_exchange)
    else:
        h1 = dhf_nmr.make_h10rkb(mol, dm0, gauge_orig, verbose=log)
    if gauge_orig is None:
        h1 += dhf_nmr.make_h10giao(mol, dm0, verbose=log, hyb=hyb,
                                   lr_exchange=lr_exchange)
    t0 = log.timer('first-order Fock matrix without XC', *t0)
    if xctype != 'HF' and (mb == 'RMB' or gauge_orig is None or
                           (xctype == 'MGGA' and nmrobj.tau_gauge != 'none')):
        if mf.grids.coords is None:
            mf.grids.build(with_non0tab=True)
        max_memory = max(2000, mf.max_memory * .8 - lib.current_memory()[0])
        vxc, kern = closed_shell_kernel(mf._numint, mol, mf.grids, mf.xc, dm0,
                                        max_memory, with_vxc=True)
        kcur = None
        if xctype == 'MGGA' and nmrobj.tau_gauge == 'dobson':
            kcur = current_kernel(mf._numint, mol, mf.grids, mf.xc, dm0, vxc, max_memory)
        h1 += explicit_xc_matrices(mf._numint, mol, mf.grids, xctype, vxc,
                                   kern, dm0, mb, gauge_orig,
                                   nmrobj.spin_density, max_memory,
                                   tau_gauge=nmrobj.tau_gauge, kcur=kcur)
        log.timer('XC terms of the field-dependent basis', *t0)
    if nmrobj.chkfile:
        lib.chkfile.dump(nmrobj.chkfile, 'nmr/h1', h1)
    return h1


def gen_vind(mf, mo_coeff, mo_occ, spin_density='betasigma', tau_gauge='dobson'):
    '''Induced potential: triplet kernel plus scaled exact exchange, and
    for meta-GGA functionals the kernel of the current density.

    The Coulomb term is left out: the first-order charge density of a
    closed shell in a magnetic field is zero.
    '''
    _check_method(mf)
    _spin_sign(spin_density)
    mol = mf.mol
    ni = mf._numint
    _check_tau_gauge(tau_gauge)
    xctype, hyb, lr_exchange = _xc_type(mf)
    if mf.grids.coords is None:
        mf.grids.build(with_non0tab=True)
    orbo = mo_coeff[:,mo_occ > 0]
    nmo = mo_coeff.shape[1]
    nocc = orbo.shape[1]
    dm0 = (orbo * mo_occ[mo_occ > 0]) @ orbo.conj().T
    max_memory = max(2000, mf.max_memory * .8 - lib.current_memory()[0])
    vxc, kern = closed_shell_kernel(ni, mol, mf.grids, mf.xc, dm0, max_memory,
                                    with_vxc=True)
    kcur = None
    if xctype == 'MGGA' and tau_gauge == 'dobson':
        kcur = current_kernel(ni, mol, mf.grids, mf.xc, dm0, vxc, max_memory)

    grid_kernel = None
    if kern is not None:
        # kernel_response and current_response in the occupied orbitals
        grid_kernel = dks_orbital.OrbitalKernel(
            mol, mf.grids, kern, orbo, _spin_sign(spin_density), kcur,
            max_memory=max_memory * .5)
    orbo = numpy.asarray(orbo, order='C')
    mo_bra = numpy.asarray(mo_coeff.conj().T, order='C')

    def vind(mo1):
        c1 = numpy.array([lib.dot(mo_coeff, numpy.asarray(x, order='C'))
                          for x in mo1.reshape(-1, nmo, nocc)])
        if grid_kernel is None:
            v1 = numpy.zeros_like(c1, dtype=numpy.complex128)
        else:
            v1 = grid_kernel(c1)
        if abs(hyb) > 1e-10 or lr_exchange is not None:
            dm1 = numpy.array([lib.dot(x, orbo.conj().T) for x in c1])
            dm1 = dm1 + dm1.conj().transpose(0, 2, 1)
            vk = 0
            if abs(hyb) > 1e-10:
                vk = vk + hyb * mf.get_k(mol, dm1, hermi=1)
            if lr_exchange is not None:
                vk = vk + lr_exchange[0] * mf.get_k(mol, dm1, hermi=1,
                                                    omega=lr_exchange[1])
            v1 -= numpy.array([lib.dot(x, orbo) for x in vk])
        return numpy.array([lib.dot(mo_bra, x) for x in v1]).ravel()
    return vind


class NMR(dhf_nmr.NMR):
    __doc__ = 'Dirac-Kohn-Sham magnetic shielding constants (experimental)'

    def __init__(self, scf_method):
        dhf_nmr.NMR.__init__(self, scf_method)
        self.spin_density = 'betasigma'
        self.tau_gauge = 'dobson'
        self._keys = self._keys.union(['spin_density', 'tau_gauge'])

    def dump_flags(self, verbose=None):
        dhf_nmr.NMR.dump_flags(self, verbose)
        logger.info(self, 'spin density = %s', self.spin_density)
        logger.info(self, 'gauge treatment of tau (meta-GGA) = %s', self.tau_gauge)
        return self

    def _check_method(self, mf):
        _check_method(mf)
        dhf_nmr._check_closed_shell(mf)
        dhf_nmr._check_time_reversal(self, mf)
        _spin_sign(self.spin_density)
        _check_tau_gauge(self.tau_gauge)

    make_h10 = get_fock = get_fock

    def gen_vind(self, mf, mo_coeff, mo_occ):
        return gen_vind(mf, mo_coeff, mo_occ, self.spin_density, self.tau_gauge)


dks_scf.DKS.NMR = lib.class_as_method(NMR)
