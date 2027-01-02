#!/usr/bin/env python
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
import numpy as np
from pyscf import gto, scf
from pyscf.prop.hfc import dhf
from pyscf.prop.nmr.dhf_ku import magnetised_guess


class TestLegacyDHFHyperfine(unittest.TestCase):
    """Centre selection only. This legacy routine divides by the effective
    spin of one unoriented determinant and has not been validated; the
    tested four-component hyperfine code is pyscf.prop.nmr.dhf_ku."""
    def test_one_operator_per_nucleus(self):
        # Before 28 December 2026 the operator of atom 0 was used for every
        # nucleus: three inequivalent H atoms had identical rows.
        mol = gto.M(atom='H 0 0 0; H 0 0 1.35; H .8 0 2.5', unit='B', spin=1,
                    basis='sto-3g', verbose=0)
        origin = mol._env[gto.PTR_RINV_ORIG:gto.PTR_RINV_ORIG+3].copy()
        h = [dhf.make_h01(mol, k) for k in range(3)]
        np.testing.assert_array_equal(mol._env[gto.PTR_RINV_ORIG:gto.PTR_RINV_ORIG+3], origin)
        with mol.with_rinv_origin(mol.atom_coord(2)):
            n2c = mol.nao_2c()
            np.testing.assert_allclose(h[2][:,:n2c,n2c:],
                                       .5 * mol.intor('int1e_sa01sp_spinor', 3))
        self.assertGreater(abs(h[0] - h[1]).max(), 1e-2)
        # spin along (1, 1, 1): every column of the tensor is defined
        mf = scf.dhf.DHF(mol)
        mf.kernel(magnetised_guess(mol, (1, 1, 1)))
        self.assertTrue(mf.converged)
        a = dhf.HFC(mf).kernel()
        self.assertEqual(a.shape, (3, 3))
        dm = mf.make_rdm1()
        for k in range(3):
            self.assertGreater(abs(a[k] - a[(k+1) % 3]).max(), 1.)
            # each row is the expectation value of its own operator
            ek = np.einsum('xij,ji->x', h[k], dm).real
            e0 = np.einsum('xij,ji->x', h[0], dm).real
            np.testing.assert_allclose(a[k] * e0, a[0] * ek, rtol=1e-8,
                                       atol=1e-8 * abs(a[0] * ek).max())

    def test_spin_component_zero(self):
        # Without spin along an axis the column is 0/0. The result was NaN or
        # noise, depending on the rounding errors of the SCF.
        mol = gto.M(atom='H 0 0 0; H 0 0 1.35; H .8 0 2.5', unit='B', spin=1,
                    basis='sto-3g', verbose=0)
        for direction, axes in (((1, 0, 1), 'y'), ((0, 0, 1), 'x, y')):
            mf = scf.dhf.DHF(mol)
            mf.kernel(magnetised_guess(mol, direction))
            self.assertTrue(mf.converged)
            with self.assertRaisesRegex(ValueError, 'no component along %s,' % axes):
                dhf.HFC(mf).kernel()


if __name__ == '__main__':
    unittest.main()
