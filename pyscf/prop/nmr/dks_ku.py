#!/usr/bin/env python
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
Open-shell (Kramers-unrestricted) Dirac-Kohn-Sham: g tensor, hyperfine
tensors and NMR shieldings of paramagnetic molecules. Experimental.

The scheme is that of pyscf.prop.nmr.dhf_ku (three determinants magnetised
along the principal axes of g g^T, each used with the field direction that
exerts no torque on it). What Kohn-Sham adds:

* The exchange-correlation energy is a functional of the density n and of
  the spin density vector m that does not change when the spin is turned:
  the locally collinear form e(n, |m|) for LDA ('ncol') or the
  multicollinear approach ('mcol', needs the mcfun library) for LDA and
  GGA. For LDA the two are the same functional. The collinear default of
  PySCF ('col') depends on the direction of the spin and is not accepted.
* The reference has a spin density, so the kernel couples n and the three
  components of m, the first-order charge density is not zero (Coulomb
  response), and the field-dependent basis functions change n as well as m.
* g is the derivative of the energy in the field-dependent basis,

      E1 = Tr[D (h1 + G1[D]/2)] + int v_xc . rho^(b) - Tr[W S1],

  rho^(b) = (n, m) made by the basis derivatives with the zero-field
  density matrix.

The spin density is m = psi^+ beta Sigma psi (spin_density='betasigma',
as in PySCF) or psi^+ Sigma psi ('sigma', as in ReSpect and by default in
DIRAC). Unlike for closed shells the choice changes the reference itself.

Limits: LDA, GGA and their global hybrids; no meta-GGA, no range
separation; the kernel is kept in memory (16 numbers per grid point for
LDA, 256 for GGA).
'''

import numpy
from scipy.linalg import blas
from pyscf import lib, dft
from pyscf.lib import logger
from pyscf.dft import dks as dks_scf
from pyscf.dft import gen_grid, r_numint, xc_deriv
from pyscf.prop.nmr import dhf as dhf_nmr
from pyscf.prop.nmr import dks as dks_nmr
from pyscf.prop.nmr import dhf_ku, dks_orbital

SCHEMES = ('ncol', 'mcol')


def _hdot(a, b):
    '''a^+ b for C-contiguous complex matrices, without copies.'''
    return blas.zgemm(1., b.T, a.T, trans_b=2).T


def _spin_weighted(w, a):
    '''(w0 + w.sigma) a for two-spinors a (2, ngrids, n) and real w
    (4, ngrids).'''
    out = numpy.empty(a.shape, dtype=numpy.complex128)
    out[0] = (w[0] + w[3])[:,None] * a[0]
    out[0] += (w[1] - 1j*w[2])[:,None] * a[1]
    out[1] = (w[1] + 1j*w[2])[:,None] * a[0]
    out[1] += (w[0] - w[3])[:,None] * a[1]
    return out


# Grid points with fewer electrons than this (density times weight) are left
# out of the average over the spin directions.
POINT_CUTOFF = 1e-15
# Largest relative spin polarization (see spin_polarization) for which this
# number of spin directions gives the average of the full number. The
# errors, weighted with the grid, are below 1e-13 for potential and kernel.
DIRECTIONS = ((.1, 50), (.2, 110), (.4, 194), (.6, 302), (.7, 434))


def spin_polarization(rho):
    '''Size of the spin density relative to the density at each grid point:
    the larger one of |m|/n and |grad m| / max(|grad n|, 2 k_F n). The
    average of the functional over the spin directions converges like a
    power series in this number.'''
    n = abs(rho[0,0]) + 1e-300
    z = numpy.linalg.norm(rho[1:,0], axis=0) / n
    if rho.shape[1] > 1:
        dm = numpy.sqrt((rho[1:,1:4]**2).sum(axis=(0, 1)))
        dn = numpy.linalg.norm(rho[0,1:4], axis=0)
        kf = (3 * numpy.pi**2)**(1./3) * n**(4./3)
        z = numpy.maximum(z, dm / numpy.maximum(dn, 2 * kf))
    return z


class NumInt(r_numint.RNumInt):
    '''Numerical integration for a functional of (n, m) that is invariant
    under rotations of the spin, with either definition of the spin
    density. Replaces the exchange-correlation matrix of RNumInt.'''

    collinear = 'mcol'
    spin_density = 'betasigma'

    def density(self, mol, ao, dm, mask, xctype):
        '''(n, m_x, m_y, m_z), with gradients for GGA, of a Hermitian
        density matrix: real, shape (4, nvar, ngrids). A matrix in the
        two-component spinor basis is taken with the large-component
        functions alone, as in a two-component calculation.'''
        n2c = mol.nao_2c()
        c1 = .5 / lib.param.LIGHT_SPEED
        sgn = dks_nmr._spin_sign(self.spin_density)
        rho = r_numint._eval_rho_2c(mol, ao[:2], numpy.array(dm[:n2c,:n2c], order='C'),
                                    mask, xctype, 1)
        if dm.shape[0] == n2c:      # two-component density matrix
            return rho.reshape(4, -1, rho.shape[-1])
        rhos = r_numint._eval_rho_2c(mol, ao[2:], numpy.array(dm[n2c:,n2c:], order='C'),
                                     mask, xctype, 1)
        rho[0] += c1**2 * rhos[0]
        rho[1:4] += sgn * c1**2 * rhos[1:4]
        return rho.reshape(4, -1, rho.shape[-1])

    def eval_tm(self, xc_code, rho, deriv=1, xctype=None, weight=None):
        '''Energy per particle and derivatives of the energy density with
        respect to rho (4, nvar, ngrids): vxc (4, nvar, ngrids) and, for
        deriv=2, fxc (4, nvar, 4, nvar, ngrids). With the weights of the
        grid points, those without electrons (POINT_CUTOFF) are skipped in
        the multicollinear form.'''
        if xctype is None:
            xctype = self._xc_type(xc_code)
        if self.collinear == 'mcol':
            ngrids = rho.shape[-1]
            keep = None
            if weight is not None:
                keep = numpy.where(abs(rho[0,0] * weight) > POINT_CUTOFF)[0]
                if 0 < keep.size < ngrids:
                    rho = rho[...,keep]
                else:
                    keep = None
            out = self._multicollinear(xc_code, rho, deriv, xctype)
            if keep is not None:
                for k, x in enumerate(out):
                    if x is not None:
                        out[k] = numpy.zeros(x.shape[:-1] + (ngrids,))
                        out[k][...,keep] = x
            return tuple(out)
        if self.collinear != 'ncol':
            raise ValueError("collinear must be 'ncol' or 'mcol', not %r" % self.collinear)
        if xctype != 'LDA':
            raise NotImplementedError("The locally collinear form ('ncol') is for LDA only; "
                                      "use collinear='mcol'")
        ngrids = rho.shape[-1]
        n, m = rho[0,0], rho[1:4,0]
        s = numpy.linalg.norm(m, axis=0)
        col = self.copy()
        col.collinear = 'col'
        rc = numpy.zeros((4, ngrids))
        rc[0], rc[3] = n, s
        out = col.eval_xc_eff(xc_code, rc, deriv=deriv, xctype='LDA')
        v = xc_deriv.ud2ts(out[1])[:,0]                # d/dn, d/ds
        with numpy.errstate(divide='ignore', invalid='ignore'):
            u = numpy.where(s > 1e-30, m / s, 0.)
        vxc = numpy.zeros((4, 1, ngrids))
        vxc[0,0] = v[0]
        vxc[1:4,0] = v[1] * u
        if deriv < 2:
            return out[0], vxc, None
        f = xc_deriv.ud2ts(out[2])[:,0,:,0]
        # transverse kernel (de/ds)/s; its limit for s -> 0 is d2e/ds2
        small = s <= 1e-5 * abs(n)
        with numpy.errstate(divide='ignore', invalid='ignore'):
            t = numpy.where(small, f[1,1], v[1] / s)
        fxc = numpy.zeros((4, 1, 4, 1, ngrids))
        fxc[0,0,0,0] = f[0,0]
        fxc[0,0,1:4,0] = fxc[1:4,0,0,0] = f[0,1] * u
        fxc[1:4,0,1:4,0] = (f[1,1] - t) * u[:,None] * u[None,:]
        for i in range(1, 4):
            fxc[i,0,i,0] += t
        return out[0], vxc, fxc

    def _multicollinear(self, xc_code, rho, deriv, xctype):
        '''Average over the spin directions. Points with a small spin
        polarization need fewer directions than spin_samples.'''
        z = spin_polarization(rho)
        groups = []
        low = -1.
        for high, samples in DIRECTIONS:
            if samples < self.spin_samples:
                groups.append((samples, numpy.where((z > low) & (z <= high))[0]))
                low = high
        groups.append((self.spin_samples, numpy.where(~(z <= low))[0]))
        r = rho[:,0] if xctype == 'LDA' else rho
        out = [None] * 3
        for samples, idx in groups:
            if idx.size == 0:
                continue
            ni = self.copy()
            ni.spin_samples = samples
            val = ni.mcfun_eval_xc_adapter(xc_code)(
                xc_code, numpy.array(r[...,idx]), deriv=deriv, xctype=xctype)
            for k in range(deriv + 1):
                if out[k] is None:
                    out[k] = numpy.zeros(val[k].shape[:-1] + (rho.shape[-1],))
                out[k][...,idx] = val[k]
        return out

    def potential_matrix(self, mol, ao, w, mask):
        '''sum_s int w[s] . (Phi^+ O_s Phi and its gradient) for a real
        potential w (4, nvar, ngrids) that includes the weights:
        four-component Hermitian matrix, or two-component if ao has the
        large functions only.'''
        n2c = mol.nao_2c()
        c1 = .5 / lib.param.LIGHT_SPEED
        sgn = dks_nmr._spin_sign(self.spin_density)
        shls_slice = (0, mol.nbas)
        ao_loc = mol.ao_loc_2c()
        ws = w.copy()
        ws[1:4] *= sgn

        def half(a, w):
            # one matrix product: a0^+ [(w0/2) a0 + sum_p w_p d_p a], with
            # the 2x2 spin structure of the weights applied to the ket
            if a.ndim == 3:
                a0 = a
                ket = _spin_weighted(.5 * w[:,0], a0)
            else:
                a0 = numpy.ascontiguousarray(a[:,0])
                ket = _spin_weighted(.5 * w[:,0], a0)
                for p in range(1, 4):
                    ket += _spin_weighted(w[:,p], a[:,p])
            n = a0.shape[-1]
            return _hdot(a0.reshape(-1, n), ket.reshape(-1, n))
        x = half(ao[:2], w)
        if len(ao) == 2:
            return x + x.conj().T
        vmat = numpy.zeros((n2c*2, n2c*2), dtype=numpy.complex128)
        vmat[:n2c,:n2c] = x + x.conj().T
        x = half(ao[2:], ws) * c1**2
        vmat[n2c:,n2c:] = x + x.conj().T
        return vmat

    def get_vxc(self, mol, grids, xc_code, dms, spin=0, relativity=1, hermi=1,
                max_memory=2000, verbose=None):
        xctype = self._xc_type(xc_code)
        dms = numpy.asarray(dms)
        shape = dms.shape
        dms = dms.reshape(-1, *shape[-2:])
        n4c = shape[-1]
        nelec = numpy.zeros(len(dms))
        excsum = numpy.zeros(len(dms))
        vmat = numpy.zeros((len(dms), n4c, n4c), dtype=numpy.complex128)
        if xctype in ('LDA', 'GGA'):
            ao_deriv = 0 if xctype == 'LDA' else 1
            for ao, mask, weight, coords \
                    in self.block_loop(mol, grids, n4c, ao_deriv, max_memory,
                                       with_s=n4c != mol.nao_2c()):
                for i, dm in enumerate(dms):
                    rho = self.density(mol, ao, dm, mask, xctype)
                    exc, vxc = self.eval_tm(xc_code, rho, 1, xctype, weight)[:2]
                    den = rho[0,0] * weight
                    nelec[i] += den.sum()
                    excsum[i] += den.dot(exc)
                    vmat[i] += self.potential_matrix(mol, ao, vxc * weight, mask)
        elif xctype != 'HF':
            raise NotImplementedError('Open-shell DKS with functional %s' % xc_code)
        if len(dms) == 1:
            nelec, excsum = nelec[0], excsum[0]
        return nelec, excsum, vmat.reshape(shape)

    r_vxc = get_vxc

    def get_fxc(self, *args, **kwargs):
        raise NotImplementedError('use kernel_matrices of pyscf.prop.nmr.dks_ku')

    r_fxc = get_fxc


def _check_method(mf):
    if not isinstance(mf, dks_scf.KohnShamDFT):
        raise TypeError('A Dirac-Kohn-Sham reference is required')
    if not isinstance(mf._numint, NumInt):
        raise TypeError('The reference must use pyscf.prop.nmr.dks_ku.NumInt '
                        '(see dks_ku.reference)')
    dhf_nmr._check_hamiltonian(mf)
    xctype, hyb, lr_exchange = dks_nmr._xc_type(mf)
    if xctype == 'MGGA' or lr_exchange is not None:
        raise NotImplementedError('Open-shell DKS response with meta-GGA or '
                                  'range-separated functionals')
    return xctype, hyb


def scf_object(mol, xc, collinear=None, spin_density='betasigma', grids_level=None):
    '''Kramers-unrestricted DKS object with a rotationally invariant
    functional. collinear: 'ncol' (LDA), 'mcol', or None for 'ncol' with
    LDA and 'mcol' otherwise.'''
    mf = dks_scf.DKS(mol)
    mf.xc = xc
    ni = NumInt()
    dks_nmr._spin_sign(spin_density)
    ni.spin_density = spin_density
    if collinear is None:
        collinear = 'ncol' if ni._xc_type(xc) == 'LDA' else 'mcol'
    if collinear not in SCHEMES:
        raise ValueError("collinear must be 'ncol' or 'mcol'")
    ni.collinear = collinear
    mf._numint = ni
    if grids_level is not None:
        mf.grids.level = grids_level
    _check_method(mf)
    return mf


def start(mol, xc, grids_level=None):
    '''Unrestricted non-relativistic Kohn-Sham calculation for the guess.'''
    uks = dft.UKS(mol)
    uks.xc = xc
    if grids_level is not None:
        uks.grids.level = grids_level
    return uks.run(conv_tol=1e-11, verbose=0)


def reference(mol, direction, xc, uks=None, collinear=None, spin_density='betasigma',
              grids_level=None, conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=200,
              verbose=0):
    '''Converged Kramers-unrestricted DKS determinant magnetised along
    direction.'''
    if uks is None:
        uks = start(mol, xc, grids_level)
        if not uks.converged:
            raise RuntimeError('The unrestricted starting calculation did not converge')
    mf = scf_object(mol, xc, collinear, spin_density, grids_level)
    return dhf_ku.reference(mol, direction, uks, conv_tol, conv_tol_grad, max_cycle,
                            verbose, mf=mf)


def _max_memory(mf):
    return max(2000, mf.max_memory * .8 - lib.current_memory()[0])


def cache_kernel(mf, dm0=None, deriv=2):
    '''vxc (4, nvar, ngrids) and fxc (4, nvar, 4, nvar, ngrids) of the
    reference on the grid, or (None, None) without a semilocal part.
    deriv=1: vxc only (fxc is None).'''
    mol = mf.mol
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    if xctype == 'HF':
        return None, None
    if dm0 is None:
        dm0 = mf.make_rdm1()
    if mf.grids.coords is None:
        mf.grids.build(with_non0tab=True)
    ao_deriv = 0 if xctype == 'LDA' else 1
    rho = []
    for ao, mask, weight, coords \
            in ni.block_loop(mol, mf.grids, dm0.shape[0], ao_deriv, _max_memory(mf),
                             with_s=dm0.shape[0] != mol.nao_2c()):
        rho.append(ni.density(mol, ao, dm0, mask, xctype))
    rho = numpy.concatenate(rho, axis=-1)
    return ni.eval_tm(mf.xc, rho, deriv, xctype, mf.grids.weights)[1:]


def kernel_matrices(mf, fxc, dms):
    '''Matrices of the kernel acting on the densities of the Hermitian
    density matrices dms.'''
    mol = mf.mol
    ni = mf._numint
    dms = numpy.asarray(dms)
    dms = dms.reshape(-1, *dms.shape[-2:])
    n4c = dms.shape[-1]
    vmat = numpy.zeros((len(dms), n4c, n4c), dtype=numpy.complex128)
    if fxc is None:
        return vmat
    xctype = ni._xc_type(mf.xc)
    ao_deriv = 0 if xctype == 'LDA' else 1
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, mf.grids, n4c, ao_deriv, _max_memory(mf),
                             with_s=n4c != mol.nao_2c()):
        p0, p1 = p1, p1 + weight.size
        k = fxc[...,p0:p1]
        for i, dm in enumerate(dms):
            rho1 = ni.density(mol, ao, dm, mask, xctype)
            w = numpy.einsum('sxtyg,tyg->sxg', k, rho1) * weight
            vmat[i] += ni.potential_matrix(mol, ao, w, mask)
    return vmat


def _potential_matrices(mf, vxc):
    '''Matrix of the potential vxc (4, nvar, ngrids).'''
    mol = mf.mol
    ni = mf._numint
    n4c = mf.mo_coeff.shape[0]
    vmat = numpy.zeros((n4c, n4c), dtype=numpy.complex128)
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, mf.grids, n4c, 0 if ni._xc_type(mf.xc) == 'LDA' else 1,
                             _max_memory(mf), with_s=n4c != mol.nao_2c()):
        p0, p1 = p1, p1 + weight.size
        vmat += ni.potential_matrix(mol, ao, vxc[...,p0:p1] * weight, mask)
    return vmat


def explicit_xc_matrices(mf, vxc, fxc, dm0, mb='RMB', gauge_orig=None,
                         with_potential=True):
    '''Exchange-correlation terms of the field-dependent basis for a
    density matrix with a spin density, for the three field directions:

        vpot_kl = int v_xc . (Phi_k^(b)+ O Phi_l + Phi_k^+ O Phi_l^(b)),
        vker_kl = int (f_xc rho^(b)) . Phi_k^+ O Phi_l,

    O = (1, Omega) and rho^(b) = 2 Re sum D_lk Phi_k^+ O Phi_l^(b), the
    density and spin density that the basis derivatives make with dm0.
    Returns vpot and vker, each (3, n, n); vker is None if fxc is, vpot is
    None without with_potential. For a density matrix in the
    two-component spinor basis: London orbitals without small components
    (mb is not used).'''
    mol = mf.mol
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    sgn = dks_nmr._spin_sign(ni.spin_density)
    n2c = mol.nao_2c()
    two_c = dm0.shape[0] == n2c
    if two_c:
        mb = 'RKB'
    c1 = .5 / lib.param.LIGHT_SPEED
    ao_deriv = 0 if xctype == 'LDA' else 1
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_2c()
    dmll = numpy.array(dm0[:n2c,:n2c], order='C')
    dmss = numpy.array(dm0[n2c:,n2c:], order='C')
    xll = numpy.zeros((3, n2c, n2c), dtype=numpy.complex128)
    xss = numpy.zeros_like(xll)
    vker = numpy.zeros((3,) + dm0.shape, dtype=numpy.complex128)
    max_memory = _max_memory(mf)
    blksize = dks_nmr._explicit_blksize(mf.grids, n2c, 1 if xctype == 'LDA' else 4,
                                        max_memory)
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, mf.grids, n2c, ao_deriv, max_memory,
                             blksize=blksize, with_s=not two_c):
        p0, p1 = p1, p1 + weight.size
        ao1 = dks_nmr.field_derivative_ao(mol, ao, coords, mb, gauge_orig)
        w = vxc[...,p0:p1] * weight
        ws = w.copy()
        ws[1:4] *= sgn
        for b in range(3):
            if with_potential:
                xll[b] += dks_nmr._pair_mat(mol, ao[:2], ao1[b,:2], w, mask, shls_slice,
                                            ao_loc)
                if not two_c:
                    xss[b] += dks_nmr._pair_mat(mol, ao[2:], ao1[b,2:], ws, mask,
                                                shls_slice, ao_loc)
            if fxc is None:
                continue
            rho1 = 2 * dks_nmr._pair_rho(ao[:2], ao1[b,:2], dmll).real
            if not two_c:
                rhos = 2 * dks_nmr._pair_rho(ao[2:], ao1[b,2:], dmss).real * c1**2
                rho1[0] += rhos[0]
                rho1[1:4] += sgn * rhos[1:4]
            wk = numpy.einsum('sxtyg,tyg->sxg', fxc[...,p0:p1], rho1) * weight
            vker[b] += ni.potential_matrix(mol, ao, wk, mask)
    if fxc is None:
        vker = None
    if not with_potential:
        return None, vker
    vpot = numpy.zeros((3,) + dm0.shape, dtype=numpy.complex128)
    vpot[:,:n2c,:n2c] = xll + xll.conj().transpose(0, 2, 1)
    if not two_c:
        vpot[:,n2c:,n2c:] = (xss + xss.conj().transpose(0, 2, 1)) * c1**2
    return vpot, vker


class _Response(dhf_ku._Response):
    '''Linear response of one Kramers-unrestricted DKS determinant.'''

    def _check_method(self, mf):
        _check_method(mf)

    def _kernel(self, deriv=2):
        '''vxc and fxc of the reference, kept on the SCF object. deriv=1:
        only vxc is needed.'''
        mf = self._scf
        cache = self._cache()
        if 'kernel' not in cache and (deriv == 2 or 'vxc' not in cache):
            vxc, fxc = cache_kernel(mf, deriv=deriv)
            cache['vxc'] = vxc
            if deriv == 2:
                cache['kernel'] = fxc
        return cache['vxc'], cache.get('kernel')

    def _explicit_xc(self, gauge_orig, with_kernel=True):
        '''vpot and vker of explicit_xc_matrices for the reference; without
        the kernel vker is None.'''
        mf = self._scf
        mb = dhf_nmr._balance(self.mb)
        n4c = mf.mo_coeff.shape[0]
        vxc, fxc = self._kernel(2 if with_kernel else 1)
        if vxc is None or (mb == 'RKB' and gauge_orig is not None):
            return numpy.zeros((2, 3, n4c, n4c), dtype=numpy.complex128)
        key = ('explicit', mb, None if gauge_orig is None else tuple(gauge_orig))
        cache = self._cache()
        vpot, vker = cache.get(key, (None, None))
        if vpot is None or (with_kernel and vker is None):
            new = explicit_xc_matrices(mf, vxc, fxc if with_kernel else None,
                                       mf.make_rdm1(), mb, gauge_orig, vpot is None)
            cache[key] = vpot, vker = (new[0] if vpot is None else vpot, new[1])
        return vpot, vker

    def _fock_base(self, dm0, gauge_orig):
        '''One-electron and Coulomb terms and the scaled exact exchange.'''
        mf = self._scf
        mol = self.mol
        hyb = _check_method(mf)[1]
        log = logger.Logger(self.stdout, self.verbose)
        if dhf_nmr._balance(self.mb) == 'RMB':
            h1 = dhf_nmr.make_h10rmb(mol, dm0, gauge_orig, verbose=log, hyb=hyb)
        else:
            h1 = dhf_nmr.make_h10rkb(mol, dm0, gauge_orig, verbose=log)
        if gauge_orig is None:
            h1 += dhf_nmr.make_h10giao(mol, dm0, verbose=log, hyb=hyb)
        return h1

    def get_fock(self, dm0=None, gauge_orig=None):
        '''First-order Fock matrix at fixed density matrix. The
        exchange-correlation terms belong to the density matrix of the
        reference: dm0 only selects the other two-electron terms.'''
        if gauge_orig is None:
            gauge_orig = self.gauge_orig
        h1 = dhf_ku._Response.get_fock(self, dm0, gauge_orig)
        vpot, vker = self._explicit_xc(gauge_orig)
        return h1 + vpot + vker

    def energy_derivative(self):
        '''dE/dB_b of the determinant at zero field,

            E1 = Tr[D (h1 + G1[D]/2)] + Tr[D vpot] - Tr[W S1].
        '''
        mf = self._scf
        dm0 = mf.make_rdm1()
        occ = mf.mo_occ > 0
        co = mf.mo_coeff[:,occ]
        w = (co * mf.mo_energy[occ]).dot(co.conj().T)
        f1 = dhf_ku._Response.get_fock(self, None, self.gauge_orig)
        h1 = dhf_ku._Response.get_fock(self, numpy.zeros_like(dm0), self.gauge_orig)
        vpot = self._explicit_xc(self.gauge_orig, with_kernel=False)[0]
        s1 = self.get_ovlp(mf.mol)
        e1 = (numpy.einsum('xij,ji->x', .5 * (h1 + f1) + vpot, dm0)
              - numpy.einsum('xij,ji->x', s1, w))
        return e1.real

    def gen_vind(self, mf, mo_coeff, mo_occ):
        '''Induced potential: Coulomb, scaled exact exchange and the
        kernel in (n, m). The orbitals are those of the reference.'''
        _check_method(mf)
        if mf is not self._scf or mo_coeff is not mf.mo_coeff or mo_occ is not mf.mo_occ:
            raise ValueError('gen_vind is for the orbitals of the reference')
        self._occ = mo_occ > 0
        return self._vind

    def _exact_exchange(self):
        return _check_method(self._scf)[1]

    def _add_kernel(self, c1, v1):
        mf = self._scf
        fxc = self._kernel()[1]
        if fxc is None:
            return
        cache = self._cache()
        if 'orbital_kernel' not in cache:
            # only points where the kernel acts
            keep = numpy.where(fxc.any(axis=(0, 1, 2, 3)))[0]
            grids = lib.StreamObject()
            grids.coords = mf.grids.coords[keep]
            grids.weights = mf.grids.weights[keep]
            grids.cutoff = mf.grids.cutoff
            grids.non0tab = gen_grid.make_mask(mf.mol, grids.coords, cutoff=grids.cutoff)
            # three determinants are treated together
            cache['orbital_kernel'] = dks_orbital.OpenShellKernel(
                mf.mol, grids, fxc[...,keep], mf.mo_coeff[:,self._occ],
                dks_nmr._spin_sign(mf._numint.spin_density),
                max_memory=_max_memory(mf) / 6)
        v1 += cache['orbital_kernel'](c1)

    def _zero_field_fock(self):
        '''Fock matrix from the potential that _kernel keeps.'''
        mf = self._scf
        dm0 = mf.make_rdm1()
        vxc = self._kernel(1)[0]
        vj, vk = mf.get_jk(mf.mol, dm0, hermi=1)
        vhf = self._coulomb_exchange(vj, vk)
        if vxc is not None:
            vhf = vhf + _potential_matrices(mf, vxc)
        return mf.get_fock(vhf=vhf, dm=dm0)

    def induced_potential(self, dm1):
        mf = self._scf
        hyb = _check_method(mf)[1]
        if abs(hyb) > 1e-10:
            vj, vk = mf.get_jk(mf.mol, dm1, hermi=1)
            v1 = vj - hyb * vk
        else:
            v1 = mf.get_j(mf.mol, dm1, hermi=1)
        return v1 + kernel_matrices(mf, self._kernel()[1], dm1).reshape(numpy.shape(dm1))


class PNMR(dhf_ku.PNMR):
    '''g tensor, hyperfine tensors and shieldings of an open-shell molecule
    from three Kramers-unrestricted DKS determinants. Attributes as in
    dhf_ku.PNMR, and

        xc            functional (LDA, GGA or a global hybrid)
        collinear     'ncol' (LDA), 'mcol', or None: 'ncol' for LDA, else 'mcol'
        spin_density  'betasigma' (default) or 'sigma'
        grids_level   level of the PySCF grid (None: PySCF's default)
    '''

    def __init__(self, mol, xc, temperature=298.15):
        dhf_ku.PNMR.__init__(self, mol, temperature)
        self.xc = xc
        self.collinear = None
        self.spin_density = 'betasigma'
        self.grids_level = None
        self._keys = set(self.__dict__.keys())

    def _start(self):
        return start(self.mol, self.xc, self.grids_level)

    def _reference(self, direction, uhf):
        return reference(self.mol, direction, self.xc, uhf, self.collinear,
                         self.spin_density, self.grids_level, self.scf_conv_tol,
                         self.scf_conv_tol_grad)

    def _response(self, mf):
        obj = _Response(mf)
        obj.mb = self.mb
        obj.gauge_orig = self.gauge_orig
        obj.verbose = logger.QUIET
        return obj
