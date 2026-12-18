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
Non-relativistic rotational g-tensor for UHF
'''


import numpy
from pyscf import lib
from pyscf.prop.nmr import uhf as uhf_nmr
from pyscf.prop.magnetizability import uhf as uhf_mag
from pyscf.prop.rotational_gtensor import rhf as rhf_g
from pyscf.data import nist


def dia(magobj, gauge_orig=None):
    '''Part of rotational g-tensors. It is the direct second derivatives of
    the Lagrangian (corresponding to the zeroth order wavefunction).  Unit
    hbar/mu_N is not included.  See rotational_gtensor.rhf.dia.
    '''
    mol = magobj.mol
    im, mass_center = rhf_g.inertia_tensor(mol)
    # Eq. (35) of JCP 105, 2804 (1996); DOI:10.1063/1.472143
    e2 = uhf_mag.dia(magobj, gauge_orig)
    e2 -= uhf_mag.dia(magobj, mass_center)
    e2 = rhf_g._safe_solve(im, e2)
    return -4 * nist.PROTON_MASS_AU * e2


def para(magobj, gauge_orig=None, h1=None, s1=None, with_cphf=None):
    '''Part of rotational g-tensors from the first order wavefunctions. Unit
    hbar/mu_N is not included.  See rotational_gtensor.rhf.para.
    '''
    mol = magobj.mol
    im, mass_center = rhf_g.inertia_tensor(mol)
    mag_para = uhf_mag.para(magobj, gauge_orig, h1, s1, with_cphf)
    mag_para = rhf_g._safe_solve(im, mag_para)
    return -4 * nist.PROTON_MASS_AU * mag_para


class RotationalGTensor(rhf_g.RotationalGTensor):
    '''Rotational g-tensors for UHF'''
    dia = dia
    para = para
    get_fock = uhf_nmr.get_fock

from pyscf import scf
scf.uhf.UHF.RotationalGTensor = lib.class_as_method(RotationalGTensor)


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

    mf = scf.UHF(mol).run()
    rotg = mf.RotationalGTensor()
    m = rotg.kernel()
    print(m[0,0] - 0.7402795591782753)

    rotg.gauge_orig = (0,0,.1)
    m = rotg.kernel()
    print(m[0,0] - 0.7596509670152477)

    mol.atom = '''C  ,  0.   0.   0.
                  O  ,  0.   0.   1.1283
                  '''
    mol.basis = 'ccpvdz'
    mol.build()
    mf = scf.UHF(mol).run()
    rotg = RotationalGTensor(mf)
    m = rotg.kernel()
    print(m[0,0] - -0.280767932125611)

    mol.atom='''O      0.   0.       0.
                H      0.  -0.757    0.587
                H      0.   0.757    0.587'''
    mol.basis = 'ccpvdz'
    mol.build()
    mf = scf.UHF(mol).run()
    rotg = RotationalGTensor(mf)
    m = rotg.kernel()
    print(lib.finger(m) - 0.09398298484451235)
