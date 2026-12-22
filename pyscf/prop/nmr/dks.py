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

Stage 1: LDA, GGA and global hybrid functionals with restricted kinetic
balance (mb='RKB') and a common gauge origin. The basis then does not
depend on the magnetic field, and the only exchange-correlation term is
the kernel acting on the first-order density. London orbitals and
restricted magnetic balance need further exchange-correlation terms and
are rejected.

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

The spin density is m_i = psi^+ beta Sigma_i psi by default, as in
PySCF's DKS ground state. spin_density='sigma' uses psi^+ Sigma_i psi,
the default of DIRAC. The two differ in the sign of the small-component
part and give different shieldings.
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.dft import dks as dks_scf
from pyscf.dft import r_numint, xc_deriv
from pyscf.prop.nmr import dhf as dhf_nmr

SPIN_DENSITIES = ('betasigma', 'sigma')


def _spin_sign(spin_density):
    if spin_density not in SPIN_DENSITIES:
        raise ValueError("spin_density must be 'betasigma' or 'sigma'")
    return -1 if spin_density == 'betasigma' else 1


def _xc_type(mf):
    '''LDA, GGA or HF. Everything else is rejected.'''
    ni = mf._numint
    if mf.do_nlc():
        raise NotImplementedError('DKS shielding with a nonlocal correlation functional')
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    if abs(omega) > 1e-10:
        raise NotImplementedError('DKS shielding with a range-separated functional')
    xctype = ni._xc_type(mf.xc)
    if xctype == 'MGGA':
        raise NotImplementedError('DKS shielding with a meta-GGA functional')
    if xctype not in ('LDA', 'GGA', 'HF'):
        raise NotImplementedError('DKS shielding with functional %s' % mf.xc)
    return xctype, hyb


def _check_method(mf):
    if not isinstance(mf, dks_scf.KohnShamDFT):
        raise TypeError('nmr.DKS requires a Dirac-Kohn-Sham reference')
    dhf_nmr._check_hamiltonian(mf)
    _xc_type(mf)


def closed_shell_kernel(ni, mol, grids, xc_code, dm0, max_memory=2000):
    '''Triplet kernel d^2 e_xc / ds^2 at zero spin density on the grid.

    Returns an array of shape (nvar, nvar, ngrids), nvar = 1 (LDA) or 4
    (GGA; value and gradient of the spin density), or None if the
    functional has no semilocal part.
    '''
    xctype = ni._xc_type(xc_code)
    if xctype == 'HF':
        return None
    if xctype not in ('LDA', 'GGA'):
        raise NotImplementedError('closed-shell kernel for %s' % xctype)
    ao_deriv = 1 if xctype == 'GGA' else 0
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
    fxc = col.eval_xc_eff(xc_code, rho, deriv=2, xctype=xctype)[2]
    # (up, down) -> (total, spin); keep the spin-spin block.
    return numpy.array(xc_deriv.ud2ts(fxc)[1,:,1,:], order='C')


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
    if xctype == 'LDA':
        fmat, ao_deriv = r_numint._mcol_lda_vxc_mat, 0
    else:
        fmat, ao_deriv = r_numint._mcol_gga_vxc_mat, 1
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
                             ao_loc, 1, True)
            matss[i] += fmat(mol, ao[2:], weight, None, v1, mask, shls_slice,
                             ao_loc, 1, sgn > 0)
    vmat[:,:n2c,:n2c] = matll + matll.conj().transpose(0, 2, 1)
    vmat[:,n2c:,n2c:] = (matss + matss.conj().transpose(0, 2, 1)) * c1**2
    return vmat


def gen_vind(mf, mo_coeff, mo_occ, spin_density='betasigma'):
    '''Induced potential: triplet kernel plus scaled exact exchange.

    The Coulomb term is left out: the first-order charge density of a
    closed shell in a magnetic field is zero.
    '''
    _check_method(mf)
    _spin_sign(spin_density)
    mol = mf.mol
    ni = mf._numint
    xctype, hyb = _xc_type(mf)
    if mf.grids.coords is None:
        mf.grids.build(with_non0tab=True)
    orbo = mo_coeff[:,mo_occ > 0]
    nmo = mo_coeff.shape[1]
    nocc = orbo.shape[1]
    dm0 = (orbo * mo_occ[mo_occ > 0]) @ orbo.conj().T
    max_memory = max(2000, mf.max_memory * .8 - lib.current_memory()[0])
    kern = closed_shell_kernel(ni, mol, mf.grids, mf.xc, dm0, max_memory)

    def vind(mo1):
        dm1 = lib.einsum('pa,xai,qi->xpq', mo_coeff, mo1.reshape(-1, nmo, nocc),
                         orbo.conj())
        dm1 = dm1 + dm1.conj().transpose(0, 2, 1)
        v1 = kernel_response(ni, mol, mf.grids, mf.xc, kern, dm1,
                             spin_density, max_memory)
        if abs(hyb) > 1e-10:
            v1 -= hyb * mf.get_k(mol, dm1, hermi=1)
        return lib.einsum('pa,xpq,qi->xai', mo_coeff.conj(), v1, orbo).ravel()
    return vind


class NMR(dhf_nmr.NMR):
    __doc__ = 'Dirac-Kohn-Sham magnetic shielding constants (experimental)'

    def __init__(self, scf_method):
        dhf_nmr.NMR.__init__(self, scf_method)
        self.spin_density = 'betasigma'
        self._keys = self._keys.union(['spin_density'])

    def dump_flags(self, verbose=None):
        dhf_nmr.NMR.dump_flags(self, verbose)
        logger.info(self, 'spin density = %s', self.spin_density)
        return self

    def _check_method(self, mf):
        _check_method(mf)
        _spin_sign(self.spin_density)
        # The exchange-correlation terms of a field-dependent basis are
        # not implemented yet.
        if self.gauge_orig is None:
            raise NotImplementedError(
                'DKS shielding with London orbitals. Use mb="RKB" and a '
                'common gauge origin.')
        if dhf_nmr._balance(self.mb) != 'RKB':
            raise NotImplementedError(
                'DKS shielding with restricted magnetic balance. Use '
                'mb="RKB" and a common gauge origin.')

    def gen_vind(self, mf, mo_coeff, mo_occ):
        return gen_vind(mf, mo_coeff, mo_occ, self.spin_density)


dks_scf.DKS.NMR = lib.class_as_method(NMR)
