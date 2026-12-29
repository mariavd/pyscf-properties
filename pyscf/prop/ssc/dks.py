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

LDA and GGA functionals with global or range-separated exact exchange;
restricted kinetic balance (RKB) or restricted magnetic balance (RMB, in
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

Meta-GGA functionals are refused: their kinetic energy density depends on
the vector potential of the nuclear moments, which is not implemented.

spin_density selects the spin density of the kernel, 'betasigma'
(psi^+ beta Sigma psi, PySCF's DKS ground state; default) or 'sigma'
(psi^+ Sigma psi, DIRAC and ReSpect).
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.dft import dks as dks_scf
from pyscf.prop.nmr import dks as dks_nmr
from pyscf.prop.nmr import dhf as dhf_nmr
from pyscf.prop.ssc import dhf as dhf_ssc


def _check_method(mf):
    dks_nmr._check_method(mf)
    if dks_nmr._xc_type(mf)[0] == 'MGGA':
        raise NotImplementedError('DKS spin-spin couplings with a meta-GGA functional')
    dhf_nmr._check_closed_shell(mf)


def gen_vind(mf, mo_coeff, mo_occ, spin_density='betasigma'):
    '''Induced potential in the vir-occ block, for amplitudes in the
    vir-occ block: the interface of pyscf.prop.ssc.dhf.gen_vind with the
    potential of pyscf.prop.nmr.dks.gen_vind.'''
    _check_method(mf)
    occidx = mo_occ > 0
    nmo = mo_occ.size
    nocc = numpy.count_nonzero(occidx)
    nvir = nmo - nocc
    full = dks_nmr.gen_vind(mf, mo_coeff, mo_occ, spin_density, 'none')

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
        self._keys = self._keys.union(['spin_density'])

    def dump_flags(self, verbose=None):
        dhf_ssc.SpinSpinCoupling.dump_flags(self, verbose)
        logger.info(self, 'spin density = %s', self.spin_density)
        return self

    def _check_method(self, mf):
        _check_method(mf)

    def gen_vind(self, mf, mo_coeff, mo_occ):
        if self.mb.upper().startswith('ST'):
            raise NotImplementedError('DKS spin-spin couplings in the Sternheim '
                                      'approximation; use mb = RMB or RKB')
        dhf_nmr._check_time_reversal(self, mf)
        return gen_vind(mf, mo_coeff, mo_occ, self.spin_density)

SSC = SpinSpinCoupling

dks_scf.DKS.SSC = dks_scf.DKS.SpinSpinCoupling = lib.class_as_method(SSC)
