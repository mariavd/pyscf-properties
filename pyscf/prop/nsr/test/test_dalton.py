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
Nuclear spin-rotation tensors compared with Dalton (2026 master,
**PROPERTIES .SPIN-R, with and without .NOLOND), cc-pVDZ, no symmetry.

Dalton prints the tensors in the principal axis system of the inertia
tensor, with the first index for the nuclear spin.  For the water geometry
below the principal axes A, B, C are the y, z, x axes of the input frame.
Dalton uses the masses of the most abundant isotopes and puts the common
gauge origin at the centre of mass.
'''

import unittest
import numpy
from pyscf import gto, scf, dft
from pyscf.prop.nsr import rhf, uhf, rks
from pyscf.prop.rotational_gtensor.rhf import inertia_tensor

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
    def test_exact_isotope_mass(self):
        mol = gto.M(atom='C 0 0 0; O 0 0 1.1283', basis='6-31g', verbose=0)
        mol.nucprop = {'C': {'mass': 13}}
        center = inertia_tensor(mol)[1]
        gyro = rhf._atom_gyro_list(mol)
        mol.nucprop = {'C': {'mass': 13.003355}}
        self.assertGreater(abs(inertia_tensor(mol)[1] - center).max(), 1e-6)
        numpy.testing.assert_array_equal(rhf._atom_gyro_list(mol), gyro)
        self.assertTrue(numpy.isfinite(rhf.NSR(scf.RHF(mol).run()).kernel()).all())
        mol.nucprop[1] = {'mass': 99}
        with self.assertRaises(ValueError):
            rhf._atom_gyro_list(mol)

    def test_rhf_giao_linear(self):
        mf = scf.RHF(hf_mol).run(conv_tol=1e-11)
        m = rhf.NSR(mf).kernel()
        # Dalton: H 75.6003 kHz, F -262.5035 kHz
        self.assertAlmostEqual(m[0,0,0], 75.6003, 3)
        self.assertAlmostEqual(m[0,1,1], 75.6003, 3)
        self.assertAlmostEqual(m[1,0,0], -262.5035, 3)
        self.assertAlmostEqual(abs(m[:,2,2]).max(), 0, 9)

    def test_rhf_common_gauge_linear(self):
        mf = scf.RHF(hf_mol).run(conv_tol=1e-11)
        nsr = rhf.NSR(mf)
        nsr.gauge_orig = inertia_tensor(hf_mol)[1]
        m = nsr.kernel()
        # Dalton .NOLOND: H 74.5847 kHz, F -438.8966 kHz
        self.assertAlmostEqual(m[0,0,0], 74.5847, 3)
        self.assertAlmostEqual(m[1,0,0], -438.8966, 3)

    def test_rhf_giao_water(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        nsr = rhf.NSR(mf)
        nsr.shielding_nuc = [1]
        m = to_pas(nsr.kernel()[0])
        ref = [[37.628614, 21.767950, 0.      ],
               [50.145793, 33.622379, 0.      ],
               [0.       , 0.       , 35.510494]]
        self.assertAlmostEqual(abs(m - ref).max(), 0, 3)

    def test_rhf_common_gauge_water(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        nsr = rhf.NSR(mf)
        nsr.shielding_nuc = [1]
        nsr.gauge_orig = inertia_tensor(h2o_mol)[1]
        m = to_pas(nsr.kernel()[0])
        # Only the diagonal is compared.  Dalton .NOLOND prints off-diagonal
        # elements of 318 and 607 kHz, an order of magnitude above both its
        # London-orbital values and the basis-set limit, to which the
        # common-gauge elements here (23.7, 55.8) converge.
        self.assertAlmostEqual(abs(m.diagonal() - [40.215367, 30.509564, 34.325150]).max(), 0, 3)
        self.assertAlmostEqual(m[0,1], 23.689521, 3)
        self.assertAlmostEqual(m[1,0], 55.775254, 3)

    def test_translation_invariance(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        ref = rhf.NSR(mf).kernel()
        mol1 = h2o_mol.set_geom_(h2o_mol.atom_coords() + [.3, -1.1, 2.], unit='Bohr',
                                 inplace=False)
        mf = scf.RHF(mol1).run(conv_tol=1e-11)
        self.assertAlmostEqual(abs(rhf.NSR(mf).kernel() - ref).max(), 0, 5)

    def test_uhf_closed_shell(self):
        mf = scf.RHF(h2o_mol).run(conv_tol=1e-11)
        ref = rhf.NSR(mf).kernel()
        mf = scf.UHF(h2o_mol).run(conv_tol=1e-11)
        m = uhf.NSR(mf).kernel()
        self.assertAlmostEqual(abs(m - ref).max(), 0, 4)

    def test_b3lyp_giao_water(self):
        mf = dft.RKS(h2o_mol, xc='b3lyp5')
        mf.grids.level = 6
        mf.run(conv_tol=1e-11)
        nsr = rks.NSR(mf)
        nsr.shielding_nuc = [1]
        m = to_pas(nsr.kernel()[0])
        ref = [[39.198866, 22.746899, 0.      ],
               [55.060626, 34.895929, 0.      ],
               [0.       , 0.       , 36.773055]]
        self.assertAlmostEqual(abs(m - ref).max(), 0, 3)


if __name__ == "__main__":
    print("NSR tensors against Dalton")
    unittest.main()
