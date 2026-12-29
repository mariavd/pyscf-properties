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
Dirac-Kohn-Sham indirect spin-spin coupling constants for closed shells.
EXPERIMENTAL.

LDA, GGA and meta-GGA functionals with global or range-separated exact
exchange; restricted kinetic balance (RKB) or restricted magnetic balance (RMB, in
the approximation of pyscf.prop.ssc.dhf).

The magnetic moment of a nucleus is a time-odd perturbation, like a
magnetic field. For a closed-shell reference the first-order charge
density therefore vanishes and each component of the first-order spin
density sees the collinear triplet kernel, exactly as for the shieldings:
the induced potential is that of pyscf.prop.nmr.dks (kernel plus scaled
exact exchange, no Coulomb term). The perturbation operators and the
expressions for the coupling are those of the Hartree-Fock module.

The basis functions do not depend on the nuclear moments in the response
equations (RMB enters afterwards, as in pyscf.prop.ssc.dhf), so there are
no exchange-correlation terms of a perturbation-dependent basis.

Meta-GGA functionals depend on the kinetic energy density tau, which has
to be made gauge invariant in the vector potential A_K = m_K x r_K / r_K^3
of a nuclear moment (pi = p + A). tau_gauge selects how, as in
pyscf.prop.nmr.dks:

    'dobson'  tau(pi) - |j(pi)|^2 / 2n (default). For the total density
              this is tau - |j_p|^2 / 2n with the canonical current j_p:
              the vector potential cancels, and what is left is the kernel
              -(v_tau / n) j_p.j_p acting on the induced current.
    'none'    the field-free tau; for tests and for the comparison with
              non-relativistic codes that have no current term.

The tau of the spin density, 1/2 (pi psi)^+ Omega_i (pi psi), has no
current correction. To first order in the nuclear moment it changes by

    tau_i^expl = A_K . j_i,    j_i = Im psi^+ Omega_i grad psi,

at fixed orbitals, with the spin current j_i of the ground state. Its
large-component part vanishes without spin-orbit coupling; the
small-component part is of order 1/c^2 with or without it. The whole term
falls as 1/c^2 (tested) and is absent in the non-relativistic theory. Close
to the perturbing nucleus tau_i^expl behaves as |grad phi|^2 / (c^2 r^3):
finite for Gaussian functions, but growing with the tightest exponents
(logarithmically for a point nucleus), so its size has to be checked
against the basis set. It enters in three places (K_tt: the tau-tau element of the triplet
kernel, K the whole kernel acting on the spin variables m, grad m, tau):

    h1_K  +=  sum_i int (K tau_i^expl[K]) Phi^+ Omega_i Phi   (matrix),
    the same matrix of nucleus L contracted with the response to K, and
    E_LK  +=  sum_i int tau_i^expl[L] K_tt tau_i^expl[K].

nuclear_spin_tau = False leaves it out (it is not in the meta-GGA
shieldings of pyscf.prop.nmr.dks either, where only the vector potential
of the external field is kept in the tau of the spin density). With
tau_gauge = 'none' it is always left out.

spin_density selects the spin density of the kernel, 'betasigma'
(psi^+ beta Sigma psi, PySCF's DKS ground state; default) or 'sigma'
(psi^+ Sigma psi, DIRAC and ReSpect).
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.data import nist
from pyscf.dft import dks as dks_scf
from pyscf.prop.nmr import dks as dks_nmr
from pyscf.prop.nmr import dhf as dhf_nmr
from pyscf.prop.ssc import dhf as dhf_ssc


def _check_method(mf):
    dks_nmr._check_method(mf)
    dhf_nmr._check_closed_shell(mf)


def nuclear_spin_tau(ni, mol, grids, xc_code, kern, dm0, atmlst,
                     spin_density='betasigma', max_memory=2000):
    '''The change of the kinetic energy density of the spin density with
    the magnetic moments of the nuclei atmlst at fixed orbitals,
    tau_i^expl = A_K . j_i with A_K = (e_b x r_K) / r_K^3 (no alpha^2), and
    the kernel matrices that it adds to the first-order Hamiltonian.

    Returns (tau, vmat): tau of shape (natm, 3, 3, ngrids), indices
    (nucleus, component b of the moment, spin component i, grid point),
    and vmat of shape (natm, 3, n4c, n4c).
    '''
    sgn = dks_nmr._spin_sign(spin_density)
    n2c = mol.nao_2c()
    n4c = n2c * 2
    c1 = .5 / lib.param.LIGHT_SPEED
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_2c()
    dmll = numpy.array(dm0[:n2c,:n2c], order='C')
    dmss = numpy.array(dm0[n2c:,n2c:], order='C')
    natm = len(atmlst)
    ngrids = grids.weights.size
    tau = numpy.zeros((natm, 3, 3, ngrids))
    vll = numpy.zeros((natm, 3, n2c, n2c), dtype=numpy.complex128)
    vss = numpy.zeros_like(vll)
    blksize = dks_nmr._explicit_blksize(grids, n2c, 4, max_memory)
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, n2c, 1, max_memory, blksize=blksize,
                             with_s=True):
        p0, p1 = p1, p1 + weight.size
        # spin current j_i,p = Im psi^+ Omega_i d_p psi of the reference:
        # sum_kl dm_lk (d_p Phi_k)^+ Omega_i Phi_l is its complex conjugate
        # sum, so j = -Im of it
        cl = ao[:2,0] @ dmll
        cs = ao[2:,0] @ dmss
        js = numpy.zeros((3, 3, weight.size))
        for p in range(3):
            t = dks_nmr._pair_rho0(ao[:2,1+p], cl)[1:4]
            t = t + sgn * c1**2 * dks_nmr._pair_rho0(ao[2:,1+p], cs)[1:4]
            js[:,p] = -t.imag
        k = kern[:,:,p0:p1]
        for n, ia in enumerate(atmlst):
            r = coords - mol.atom_coord(ia)
            r3 = numpy.linalg.norm(r, axis=1)**3
            for b in range(3):
                a = numpy.cross(numpy.eye(3)[b], r) / r3[:,None]
                x = numpy.einsum('ipg,gp->ig', js, a)
                tau[n,b,:,p0:p1] = x
                wk = numpy.zeros((4, 5, weight.size))
                wk[1:4] = numpy.einsum('ig,yg->iyg', x, k[4]) * weight
                vll[n,b] += dks_nmr._pair_mat(mol, ao[:2], ao[:2], wk, mask,
                                              shls_slice, ao_loc)
                wk[1:4] *= sgn
                vss[n,b] += dks_nmr._pair_mat(mol, ao[2:], ao[2:], wk, mask,
                                              shls_slice, ao_loc)
    vmat = numpy.zeros((natm, 3, n4c, n4c), dtype=numpy.complex128)
    vmat[:,:,:n2c,:n2c] = vll
    vmat[:,:,n2c:,n2c:] = vss * c1**2
    return tau, vmat


def gen_vind(mf, mo_coeff, mo_occ, spin_density='betasigma', tau_gauge='none'):
    '''Induced potential in the vir-occ block, for amplitudes in the
    vir-occ block: the interface of pyscf.prop.ssc.dhf.gen_vind with the
    potential of pyscf.prop.nmr.dks.gen_vind.'''
    _check_method(mf)
    occidx = mo_occ > 0
    nmo = mo_occ.size
    nocc = numpy.count_nonzero(occidx)
    nvir = nmo - nocc
    full = dks_nmr.gen_vind(mf, mo_coeff, mo_occ, spin_density, tau_gauge)

    def vind(mo1):
        mo1 = mo1.reshape(-1, nvir, nocc)
        x = numpy.zeros((mo1.shape[0], nmo, nocc), dtype=numpy.complex128)
        x[:,~occidx] = mo1
        return full(x).reshape(-1, nmo, nocc)[:,~occidx].ravel()
    return vind


class SpinSpinCoupling(dhf_ssc.SpinSpinCoupling):
    __doc__ = 'Dirac-Kohn-Sham spin-spin coupling constants (experimental)'

    def __init__(self, scf_method):
        dhf_ssc.SpinSpinCoupling.__init__(self, scf_method)
        self.mb = 'RMB'
        self.cphf = True
        self.spin_density = 'betasigma'
        self.tau_gauge = 'dobson'
        self.nuclear_spin_tau = True
        self._spin_tau = {}
        self._keys = self._keys.union(['spin_density', 'tau_gauge',
                                       'nuclear_spin_tau', '_spin_tau'])

    def dump_flags(self, verbose=None):
        dhf_ssc.SpinSpinCoupling.dump_flags(self, verbose)
        logger.info(self, 'spin density = %s', self.spin_density)
        if self._is_mgga():
            logger.info(self, 'gauge treatment of tau = %s', self.tau_gauge)
            logger.info(self, 'nuclear vector potential in the tau of the spin '
                        'density = %s', self._with_spin_tau())
        return self

    def _is_mgga(self):
        return dks_nmr._xc_type(self._scf)[0] == 'MGGA'

    def _with_spin_tau(self):
        if self.tau_gauge not in ('dobson', 'none'):
            raise ValueError("tau_gauge must be 'dobson' or 'none'")
        return (self._is_mgga() and self.tau_gauge == 'dobson'
                and bool(self.nuclear_spin_tau))

    def spin_tau(self, atmlst):
        '''tau_i^expl on the grid and its kernel matrices for the nuclei
        atmlst (see nuclear_spin_tau); computed once per nucleus.'''
        mf = self._scf
        todo = [ia for ia in atmlst if ia not in self._spin_tau]
        if todo:
            if mf.grids.coords is None:
                mf.grids.build(with_non0tab=True)
            dm0 = mf.make_rdm1()
            max_memory = max(2000, mf.max_memory * .8 - lib.current_memory()[0])
            kern = dks_nmr.closed_shell_kernel(mf._numint, self.mol, mf.grids,
                                               mf.xc, dm0, max_memory)
            tau, vmat = nuclear_spin_tau(mf._numint, self.mol, mf.grids, mf.xc,
                                         kern, dm0, todo, self.spin_density,
                                         max_memory)
            for n, ia in enumerate(todo):
                self._spin_tau[ia] = (tau[n], vmat[n], kern[4,4])
        return [self._spin_tau[ia] for ia in atmlst]

    def make_h1(self, mol, mo_coeff, mo_occ, atmlst):
        h1 = dhf_ssc.make_h1(mol, mo_coeff, mo_occ, atmlst)
        if self._with_spin_tau():
            orbo = mo_coeff[:,mo_occ > 0]
            orbv = mo_coeff[:,mo_occ == 0]
            for n, (_, vmat, _) in enumerate(self.spin_tau(atmlst)):
                for b in range(3):
                    h1[3*n+b] = h1[3*n+b] + orbv.conj().T @ vmat[b] @ orbo
        return h1

    def make_spin_tau(self, nuc_pair=None):
        '''sum_i int tau_i^expl[L] K_tt tau_i^expl[K], the part of the
        coupling that needs no response.'''
        if nuc_pair is None: nuc_pair = self.nuc_pair
        out = numpy.zeros((len(nuc_pair), 3, 3))
        if not self._with_spin_tau():
            return out
        w = self._scf.grids.weights
        for n, (i, j) in enumerate(nuc_pair):
            (ti, _, ktt), (tj, _, _) = self.spin_tau([i, j])
            out[n] = numpy.einsum('aig,big,g->ab', ti, tj, ktt * w)
        return out * nist.ALPHA**4

    def make_dia(self, mol, dm0, nuc_pair=None, mb='RMB'):
        if nuc_pair is None: nuc_pair = self.nuc_pair
        return (dhf_ssc.make_dia(self, mol, dm0, nuc_pair, mb)
                + self.make_spin_tau(nuc_pair))

    dia = make_dia

    def _check_method(self, mf):
        _check_method(mf)

    def gen_vind(self, mf, mo_coeff, mo_occ):
        if self.mb.upper().startswith('ST'):
            raise NotImplementedError('DKS spin-spin couplings in the Sternheim '
                                      'approximation; use mb = RMB or RKB')
        dhf_nmr._check_time_reversal(self, mf)
        if self.tau_gauge not in ('dobson', 'none'):
            raise ValueError("tau_gauge must be 'dobson' or 'none'")
        tau_gauge = self.tau_gauge if self._is_mgga() else 'none'
        return gen_vind(mf, mo_coeff, mo_occ, self.spin_density, tau_gauge)

SSC = SpinSpinCoupling

dks_scf.DKS.SSC = dks_scf.DKS.SpinSpinCoupling = lib.class_as_method(SSC)
