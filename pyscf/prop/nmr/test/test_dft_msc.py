#!/usr/bin/env python
# Copyright 2014-2018 The PySCF Developers. All Rights Reserved.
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

import unittest
from unittest import mock
import numpy
from pyscf import gto
from pyscf import dft
from pyscf.prop import nmr
from pyscf.data import nist

mol = gto.Mole()
mol.verbose = 5
mol.output = '/dev/null'

mol.atom = '''
     O      0.   0.       0.
     H      0.  -0.757    0.587
     H      0.   0.757    0.587'''
mol.basis = 'ccpvdz'
mol.build()

# Reference values (2026-12, PySCF 2.15) from a direct dense CPHF solve.
# The old values predate changes in PySCF's default DFT grids and came
# from a less converged iterative solver. TOL covers the iterative error.
TOL = 3e-5

def finger(mat):
    w = numpy.cos(numpy.arange(mat.size))
    return numpy.dot(w, mat.ravel())

class KnowValues(unittest.TestCase):
    def setUp(self):
        # Keep the historical ppm conversion local to these fingerprints.
        alpha = mock.patch.object(nist, 'ALPHA', 1./137.03599967994)
        alpha.start()
        self.addCleanup(alpha.stop)

    def test_nr_lda_common_gauge(self):
        mf = dft.RKS(mol)
        mf.conv_tol_grad = 1e-8
        mf.grids.prune = False
        mf.xc = 'lda,vwn'
        mf.scf()
        m = nmr.RKS(mf)
        m.gauge_orig = (1,1,1)
        msc = m.kernel()
        self.assertAlmostEqual(finger(msc), 13.7431453001, delta=TOL)

    def test_nr_b3lyp_common_gauge(self):
        mf = dft.RKS(mol)
        mf.conv_tol_grad = 1e-8
        mf.grids.prune = False
        mf.xc = 'b3lypg'
        mf.scf()
        m = nmr.RKS(mf)
        m.gauge_orig = (1,1,1)
        msc = m.kernel()
        self.assertAlmostEqual(finger(msc), 15.2055664775, delta=TOL)

    def test_nr_lda_giao(self):
        mf = dft.RKS(mol)
        mf.conv_tol_grad = 1e-8
        mf.grids.prune = False
        mf.xc = 'lda,vwn'
        mf.scf()
        m = nmr.RKS(mf)
        msc = m.kernel()
        self.assertAlmostEqual(finger(msc), 58.6429041734, delta=TOL)

    def test_nr_b3lyp_giao(self):
        mf = dft.RKS(mol)
        mf.conv_tol_grad = 1e-8
        mf.grids.prune = False
        mf.xc = 'b3lypg'
        mf.scf()
        m = nmr.RKS(mf)
        msc = m.kernel()
        self.assertAlmostEqual(finger(msc), 55.0693772248, delta=TOL)



if __name__ == "__main__":
    print("Full Tests of RHF-MSC DHF-MSC for HF")
    unittest.main()

