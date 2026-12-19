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

'''
Magnetizabilities with GIAOs must not depend on the position of the molecule.
The tests translate an asymmetric water molecule (and its cation) away from
the origin and compare the tensors. They also compare UKS with RKS for the
closed shell, and DFT with xc='HF' with Hartree-Fock.
'''

import unittest
import numpy
from pyscf import gto, scf, dft
from pyscf.prop import magnetizability, nmr

GEOM = [['O', (0.0, 0.0, 0.0)],
        ['H', (0.0, -0.757, 0.587)],
        ['H', (0.2, 0.757, 0.587)]]
SHIFT = (1.3, -0.7, 2.1)


def make_mol(shift=(0, 0, 0), charge=0, spin=0, basis='6-31g*'):
    atom = [[a, tuple(numpy.add(x, shift))] for a, x in GEOM]
    return gto.M(atom=atom, basis=basis, charge=charge, spin=spin,
                 verbose=0)


def run_ks(mol, xc, unrestricted=False):
    mf = dft.UKS(mol) if unrestricted else dft.RKS(mol)
    mf.xc = xc
    mf.conv_tol = 1e-12
    mf.kernel()
    return mf


def mag(mf):
    if isinstance(mf, scf.uhf.UHF):
        if isinstance(mf, dft.rks.KohnShamDFT):
            return magnetizability.UKS(mf).kernel()
        return magnetizability.UHF(mf).kernel()
    if isinstance(mf, dft.rks.KohnShamDFT):
        return magnetizability.RKS(mf).kernel()
    return magnetizability.RHF(mf).kernel()


class KnownValues(unittest.TestCase):
    def test_long_range_only_translation(self):
        # LC-wPBE has no short-range exact exchange. Check both GIAO
        # Fock derivatives and the second derivatives of the energy.
        for spin, cls in ((0, nmr.RKS), (1, nmr.UKS)):
            with self.subTest(spin=spin):
                a, b = [run_ks(make_mol(t, charge=spin, spin=spin),
                               'LC_WPBE', unrestricted=bool(spin))
                        for t in ((0, 0, 0), SHIFT)]
                self.assertLess(abs(mag(a) - mag(b)).max(), 5e-6)
                self.assertLess(abs(cls(a).kernel() - cls(b).kernel()).max(), 1e-4)

    def test_empty_beta_channel(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 .76', basis='6-31g*',
                    charge=1, spin=1, verbose=0)
        for mf, cls in ((scf.UHF(mol).run(), nmr.UHF),
                        (run_ks(mol, 'b3lyp', True), nmr.UKS)):
            with self.subTest(method=cls):
                s = cls(mf).kernel()
                self.assertTrue(numpy.isfinite(s).all())
                numpy.testing.assert_allclose(s[0], s[1], atol=1e-5)
                self.assertTrue(numpy.isfinite(mag(mf)).all())

    def test_rks_translation(self):
        for xc in ('lda,vwn', 'pbe', 'b3lyp'):
            m0 = mag(run_ks(make_mol(), xc))
            m1 = mag(run_ks(make_mol(SHIFT), xc))
            self.assertAlmostEqual(abs(m0 - m1).max(), 0, 5, msg=xc)

    def test_uks_translation_open_shell(self):
        for xc in ('lda,vwn', 'pbe', 'b3lyp'):
            m0 = mag(run_ks(make_mol(charge=1, spin=1), xc, True))
            m1 = mag(run_ks(make_mol(SHIFT, charge=1, spin=1), xc, True))
            self.assertAlmostEqual(abs(m0 - m1).max(), 0, 5, msg=xc)

    def test_uks_equals_rks_closed_shell(self):
        mol = make_mol(SHIFT)
        for xc in ('lda,vwn', 'pbe', 'b3lyp'):
            m0 = mag(run_ks(mol, xc))
            m1 = mag(run_ks(mol, xc, True))
            self.assertAlmostEqual(abs(m0 - m1).max(), 0, 5, msg=xc)

    def test_ks_with_exact_exchange_equals_hf(self):
        mol = make_mol(SHIFT)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.kernel()
        self.assertAlmostEqual(abs(mag(mf) - mag(run_ks(mol, 'hf'))).max(), 0, 7)

        mol = make_mol(SHIFT, charge=1, spin=1)
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-12
        mf.kernel()
        self.assertAlmostEqual(abs(mag(mf) - mag(run_ks(mol, 'hf', True))).max(), 0, 7)

    def test_small_basis(self):
        # fewer grid points per block than the default block size of the
        # numerical integration
        mol = make_mol(basis='sto-3g')
        m = mag(run_ks(mol, 'b3lyp'))
        self.assertEqual(m.shape, (3, 3))
        m = mag(run_ks(make_mol(charge=1, spin=1, basis='sto-3g'), 'b3lyp', True))
        self.assertEqual(m.shape, (3, 3))

    def test_nmr_uks_open_shell_cphf(self):
        # coupled-perturbed equations with different numbers of alpha and
        # beta electrons
        s0 = nmr.UKS(run_ks(make_mol(charge=1, spin=1), 'b3lyp', True)).kernel()
        s1 = nmr.UKS(run_ks(make_mol(SHIFT, charge=1, spin=1), 'b3lyp', True)).kernel()
        self.assertAlmostEqual(abs(s0 - s1).max(), 0, 4)


if __name__ == "__main__":
    print("Full Tests for DFT magnetizabilities")
    unittest.main()
