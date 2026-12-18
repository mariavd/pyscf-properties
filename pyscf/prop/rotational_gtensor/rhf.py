#!/usr/bin/env python
# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

'''
Non-relativistic rotational g-tensor for RHF

Refs:
[1] J. Gauss, K. Ruud, T. Helgaker, J. Chem. Phys. 105, 2804 (1996); DOI:10.1063/1.472143
[2] S. Sauer et al., Mol. Phys. 76, 445 (1992); DOI:10.1080/00268979200101451
'''



import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.prop.nmr import rhf as rhf_nmr
from pyscf.prop.magnetizability import rhf as rhf_mag
from pyscf.data import nist
from pyscf.data import elements


def dia(magobj, gauge_orig=None):
    '''Part of rotational g-tensors. It is the direct second derivatives of
    the Lagrangian (corresponding to the zeroth order wavefunction).  Unit
    hbar/mu_N is not included.  This part may be different to the conventional
    dia-magnetic contributions of rotational g-tensors.

    The electronic contribution follows Eq. (35) of JCP 105, 2804 (1996)

        g_el = -4 m_p (xi - xi^dia(R_CM)) I^{-1}

    where xi is the magnetizability, computed with GIAOs (gauge_orig=None)
    or with a common gauge origin, and xi^dia(R_CM) is the diamagnetic
    magnetizability with the gauge origin at the centre of mass.  This
    function returns the xi^dia part; para() returns the xi^para part.
    '''
    mol = magobj.mol
    im, mass_center = inertia_tensor(mol)
    e2 = rhf_mag.dia(magobj, gauge_orig)
    e2-= rhf_mag.dia(magobj, mass_center)
    e2 = _safe_solve(im, e2)
    return -4 * nist.PROTON_MASS_AU * e2


# Note mo10 is the imaginary part of MO^1
def para(magobj, gauge_orig=None, h1=None, s1=None, with_cphf=None):
    '''Part of rotational g-tensors from the first order wavefunctions. Unit
    hbar/mu_N is not included.  This part may be different to the conventional
    para-magnetic contributions of rotational g-tensors.
    '''
    mol = magobj.mol
    im, mass_center = inertia_tensor(mol)
    # The first order Hamiltonian for rotation part is the same to the
    # first order Hamiltonian for magnetic field except a factor of 2. It can
    # be computed using the magnetizability code.
    mag_para = rhf_mag.para(magobj, gauge_orig, h1, s1, with_cphf)
    mag_para = _safe_solve(im, mag_para)
    return -4 * nist.PROTON_MASS_AU * mag_para


def inertia_tensor(mol):
    '''Inertia tensor, mass center

    Rotational g-tensors and spin-rotation tensors belong to one
    isotopologue, so the masses of the most abundant isotopes are used (as in
    Dalton and CFOUR), not the isotope-averaged atomic weights.  Other
    isotopes can be selected through mol.nucprop, e.g.
    mol.nucprop = {'C': {'mass': 13.003355}}.
    '''
    mass = mol.atom_mass_list(mass_table=elements.COMMON_ISOTOPE_MASSES)
    coords = mol.atom_coords()
    mass_center = numpy.einsum('i,ij->j', mass, coords) / mass.sum()
    coords = coords - mass_center
    im = numpy.einsum('i,ij,ik->jk', mass, coords, coords)
    im = numpy.eye(3) * im.trace() - im
    return im, mass_center


def nuc(mol):
    '''Nuclear contributions'''
    im, mass_center = inertia_tensor(mol)
    charges = mol.atom_charges()
    coords = mol.atom_coords()
    coords = coords - mass_center
    gnuc = numpy.einsum('z,zx,zy->xy', charges, coords, coords)
    gnuc = numpy.eye(3) * gnuc.trace() - gnuc

    gnuc = _safe_solve(im, gnuc)
    # unit = hbar/mu_N, mu_N is nuclear magneton
    unit = 2 * nist.PROTON_MASS_AU
    return .5 * unit * gnuc

def _safe_solve(a, b):
    '''Solve x * a = b where a is a symmetric matrix'''
    w, v = numpy.linalg.eigh(a)
    v = v[:,w>1e-12]
    a_inv = numpy.dot(v/w[w>1e-12], v.T)
    return b.dot(a_inv)


class RotationalGTensor(rhf_mag.Magnetizability):
    '''HF rotational g-tensors'''

    def dump_flags(self, verbose=None):
        rhf_mag.Magnetizability.dump_flags(self, verbose)
        if self.gauge_orig is not None:
            logger.info(self, 'Common gauge origin %s. Without GIAOs the '
                        'result depends on the gauge origin in a finite basis; '
                        'the centre of mass (Dalton .NOLOND) is the usual choice.',
                        self.gauge_orig)
        return self

    def kernel(self):
        cput0 = (logger.process_clock(), logger.perf_counter())
        self.check_sanity()
        self.dump_flags()

        mag_dia = self.dia(self.gauge_orig)
        mag_para = self.para(self.gauge_orig)
        e_nuc = nuc(self.mol)
        e2 = mag_para + mag_dia + e_nuc

        logger.timer(self, 'Rotational g-tensors', *cput0)
        if self.verbose >= logger.NOTE:
            _write = rhf_nmr._write
            _write(self.stdout, e2, '\nRotational g-tensors (au)')
            #FIXME: Dia-, para-magnetic parts are partitioned in different way
            #See JCP, 105, 2804
            #_write(self.stdout, mag_dia, 'dia-magnetic contributions (au)')
            #_write(self.stdout, mag_para, 'para-magnetic contributions (au)')
            _write(self.stdout, e_nuc, 'nuclear contributions (au)')
        return e2

    dia = dia
    para = para

from pyscf import scf
scf.hf.RHF.RotationalGTensor = lib.class_as_method(RotationalGTensor)


if __name__ == '__main__':
    from pyscf import gto
    from pyscf import scf
    mol = gto.Mole()
    mol.verbose = 7
    mol.output = '/dev/null'
    mol.atom = '''h  ,  0.   0.   .917
                  F  ,  0.   0.   0.
                  '''
    mol.basis = 'ccpvdz'
    mol.build()

    mf = scf.RHF(mol).run()
    rotg = mf.RotationalGTensor()
    m = rotg.kernel()
    print(m[0,0] - 0.74027970134806)

    rotg.gauge_orig = (0,0,.1)
    m = rotg.kernel()
    print(m[0,0] - 0.7596510928144811)

    mol.atom = '''C  ,  0.   0.   0.
                  O  ,  0.   0.   1.1283
                  '''
    mol.basis = 'ccpvdz'
    mol.build()
    mf = scf.RHF(mol).run()
    rotg = RotationalGTensor(mf)
    m = rotg.kernel()
    print(m[0,0] - -0.2807683127589239)

    mol.atom='''O      0.   0.       0.
                H      0.  -0.757    0.587
                H      0.   0.757    0.587'''
    mol.basis = 'ccpvdz'
    mol.build()
    mf = scf.RHF(mol).run()
    rotg = RotationalGTensor(mf)
    m = rotg.kernel()
    print(lib.finger(m) - 0.0939844805598348)
