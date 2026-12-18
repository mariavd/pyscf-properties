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

'''
Rotational g-tensors compared with Dalton (2026 master, **PROPERTIES
.MOLGFA, with and without .NOLOND), cc-pVDZ, no symmetry.

Dalton prints the tensor in the principal axis system of the inertia
tensor.  For the water geometry below the principal axes A, B, C are the
y, z, x axes of the input frame.  Dalton uses the masses of the most abundant
isotopes and puts the common gauge origin at the centre of mass.
'''

import unittest
import numpy
from pyscf import gto, scf, dft
from pyscf.prop.rotational_gtensor import rhf, uhf, rks, uks

def to_pas(m):
    p = numpy.eye(3)[[1,2,0]]
    return p.dot(m).dot(p.T)

def setUpModule():
    global hf_mol, h2o_mol
    hf_mol = gto.M(atom='H 0 0 0.917; F 0 0 0', basis='cc-pvdz',
                   verbose=0)
    h2o_mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                    basis='cc-pvdz', verbose=0)

def tearDownModule():
    global hf_mol, h2o_mol
    del hf_mol, h2o_mol


class KnownValues(unittest.TestCase):
    def test_inertia_tensor_isotope_masses(self):
        im, mass_center = rhf.inertia_tensor(h2o_mol)
        # Dalton principal moments in amu bohr^2
        self.assertAlmostEqual(abs(numpy.linalg.eigvalsh(im)
                                   - [2.202641, 4.124816, 6.327457]).max(), 0, 5)

    def test_rhf_linear(self):
        mf = scf.RHF(hf_mol).run(conv_tol=1e-11)
        g = rhf.RotationalGTensor(mf)
        self.assertAlmostEqual(g.kernel()[0,0], 0.74027964, 6)
        g.gauge_orig = rhf.inertia_tensor(hf_mol)[1]
        self.assertAlmostEqual(g.kernel()[0,0], 0.75796559, 6)

    def test_rhf_water(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        g = rhf.RotationalGTensor(mf)
        m = to_pas(g.kernel())
        self.assertAlmostEqual(abs(m - numpy.diag([0.66258221, 0.69854028, 0.62871377])).max(), 0, 6)
        g.gauge_orig = rhf.inertia_tensor(h2o_mol)[1]
        m = to_pas(g.kernel())
        self.assertAlmostEqual(abs(m - numpy.diag([0.69043376, 0.72553150, 0.68037928])).max(), 0, 6)

    def test_translation_invariance(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        ref = rhf.RotationalGTensor(mf).kernel()
        mol1 = h2o_mol.set_geom_(h2o_mol.atom_coords() + [.3, -1.1, 2.], unit='Bohr',
                                 inplace=False)
        mf = scf.RHF(mol1).run(conv_tol=1e-11)
        self.assertAlmostEqual(abs(rhf.RotationalGTensor(mf).kernel() - ref).max(), 0, 7)

    def test_uhf_closed_shell(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        ref = rhf.RotationalGTensor(mf).kernel()
        mf = scf.UHF(h2o_mol).run(conv_tol=1e-11)
        g = uhf.RotationalGTensor(mf)
        self.assertAlmostEqual(abs(g.kernel() - ref).max(), 0, 6)
        g.gauge_orig = (0., 0., .2)
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        g0 = rhf.RotationalGTensor(mf)
        g0.gauge_orig = (0., 0., .2)
        self.assertAlmostEqual(abs(g.kernel() - g0.kernel()).max(), 0, 6)

    def test_b3lyp_water(self):
        mf = dft.RKS(h2o_mol, xc='b3lyp5')
        mf.grids.level = 6
        mf.run(conv_tol=1e-11)
        m = to_pas(rks.RotationalGTensor(mf).kernel())
        self.assertAlmostEqual(abs(m - numpy.diag([0.61769234, 0.64629677, 0.58302004])).max(), 0, 5)

    def test_bp86(self):
        mf = dft.RKS(hf_mol, xc='bp86')
        mf.grids.level = 6
        mf.run(conv_tol=1e-11)
        self.assertAlmostEqual(rks.RotationalGTensor(mf).kernel()[0,0], 0.68366386, 5)
        mf = dft.UKS(hf_mol, xc='bp86')
        mf.grids.level = 6
        mf.run(conv_tol=1e-11)
        self.assertAlmostEqual(uks.RotationalGTensor(mf).kernel()[0,0], 0.68366386, 5)


if __name__ == "__main__":
    print("Rotational g-tensors against Dalton")
    unittest.main()
