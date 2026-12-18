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
Non-relativistic nuclear spin-rotation tensors for RKS
'''


from pyscf.prop.nmr import rks as rks_nmr
from pyscf.prop.nsr import rhf as rhf_nsr


class NSR(rhf_nsr.NSR):
    '''Nuclear-spin rotation tensors for RKS'''
    get_fock = rks_nmr.get_fock
    solve_mo1 = rks_nmr.solve_mo1

from pyscf import lib
from pyscf import dft
dft.rks.RKS.NSR = dft.rks_symm.RKS.NSR = lib.class_as_method(NSR)


if __name__ == '__main__':
    from pyscf import gto
    from pyscf import dft
    from pyscf import lib
    mol = gto.Mole()
    mol.verbose = 7
    mol.output = '/dev/null'
    mol.atom = '''h  ,  0.   0.   0.917
                  f  ,  0.   0.   0.
                  '''
    mol.basis = 'dzp'
    mol.build()

    mf = dft.RKS(mol).run(xc='b3lyp')
    rotg = mf.NSR()
    m = rotg.kernel()
    print(m[1,0,0] - -303.79676580924445)
    print(lib.finger(m) - 28.782664314452575)

    rotg.gauge_orig = (0,0,.917/lib.param.BOHR)
    m = rotg.kernel()
    print(m[0,0,0] - 279.21933931300464)
    print(lib.finger(m) - 97.7219071366655)

    mol.atom = '''C  ,  0.   0.   0.
                  O  ,  0.   0.   1.1283
                  '''
    mol.basis = 'ccpvdz'
    mol.nucprop = {'C': {'mass': 13}}
    mol.build()
    mf = dft.RKS(mol).run(xc='bp86')
    rotg = NSR(mf)
    m = rotg.kernel()
    print(m[0,0,0] - -31.060208675950925)
    print(lib.finger(m) - -10.868317411972484)

    mol.atom='''O      0.   0.       0.
                H      0.  -0.757    0.587
                H      0.   0.757    0.587'''
    mol.basis = 'ccpvdz'
    mol.build()
    mf = dft.RKS(mol).run()
    rotg = NSR(mf)
    m = rotg.kernel()
    print(lib.finger(m) - -96.41297203453419)

