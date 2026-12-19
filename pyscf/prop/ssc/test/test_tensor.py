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
Index order of the spin-spin coupling tensors. For a pair (i, j) every term
must have the first index on the moment of nucleus i and the second on
that of nucleus j, so that the terms can be added to a coupling tensor.
make_pso and make_fcsd contract the operator of nucleus i (first index)
with the response to nucleus j (second index). make_dso is checked here
against a direct numerical integration of the DSO formula, and against the
diamagnetic term of the four-component code, which has the same order.
The tensors of water without symmetry are not symmetric, so a transposed
term is caught.
'''

import unittest
import numpy
from pyscf import gto, scf, dft
from pyscf.data import nist
from pyscf.prop import ssc
from pyscf.prop.ssc import dhf as dhf_ssc


def setUpModule():
    global mol, mf
    mol = gto.M(atom='O 0 0 0.1; H 0 0.757 0.687; H 0.2 -0.757 0.587',
                basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)

def tearDownModule():
    global mol, mf
    del mol, mf


def dso_numerical(mol, dm, i, j):
    '''the energy rho A_i . A_j with A_k = alpha^2 m_k x r_k / r_k^3 on a grid'''
    grids = dft.gen_grid.Grids(mol)
    grids.level = 8
    grids.build()
    ao = mol.eval_gto('GTOval', grids.coords)
    rho = numpy.einsum('pi,ij,pj->p', ao, dm, ao)
    ri = grids.coords - mol.atom_coord(i)
    rj = grids.coords - mol.atom_coord(j)
    w = grids.weights * rho / numpy.linalg.norm(ri, axis=1)**3 / numpy.linalg.norm(rj, axis=1)**3
    # (m_i x r_i) . (m_j x r_j) = (m_i . m_j)(r_i . r_j) - (m_i . r_j)(m_j . r_i)
    e = numpy.eye(3) * numpy.sum(w * (ri * rj).sum(axis=1))
    e -= numpy.einsum('p,px,py->xy', w, rj, ri)
    return e * nist.ALPHA**4


class KnownValues(unittest.TestCase):
    def test_dso_numerical(self):
        dm = mf.make_rdm1()
        for i, j in ((1, 0), (2, 1), (0, 2)):
            ref = dso_numerical(mol, dm, i, j)
            dso = ssc.RHF(mf).make_dso(mol, dm, [(i, j)])[0]
            # the tensor is not symmetric: a transposed result fails
            asym = abs(ref - ref.T).max()
            self.assertGreater(asym, 1e-2 * abs(ref).max())
            self.assertLess(abs(dso - ref).max(), 1e-3 * asym)

    def test_dso_dhf_order(self):
        # the four-component diamagnetic term differs from DSO by
        # relativistic corrections of order 1e-3 here, not by a transpose
        dm = mf.make_rdm1()
        mfd = scf.DHF(mol).run(conv_tol=1e-10)
        for i, j in ((1, 0), (2, 1)):
            dso = ssc.RHF(mf).make_dso(mol, dm, [(i, j)])[0]
            dia = dhf_ssc.make_dia(None, mol, mfd.make_rdm1(), [(i, j)])[0]
            asym = abs(dso - dso.T).max()
            self.assertLess(abs(dia - dso).max(), 2e-3 * abs(dso).max())
            self.assertLess(abs(dia - dso).max(), 0.1 * asym)

    def test_selected_pairs(self):
        # The operator and response can have different numbers of nuclei.
        for method, cls in ((mf, ssc.RHF),
                            (dft.RKS(mol).set(xc='pbe').run(conv_tol=1e-11), ssc.RKS)):
            def orbital(pairs):
                obj = cls(method)
                obj.nuc_pair = pairs
                obj.with_fc = obj.with_fcsd = False
                return obj.kernel()

            for pairs in ([(0, 1), (0, 2)], [(1, 0), (2, 0)]):
                with self.subTest(method=cls, pairs=pairs):
                    ref = numpy.concatenate([orbital([pair]) for pair in pairs])
                    numpy.testing.assert_allclose(orbital(pairs), ref, atol=1e-14, rtol=0)

    def test_pair_order(self):
        # every term of the pair (j, i) is the transpose of that of (i, j)
        mol1 = gto.M(atom='O 0 0 0.1; H 0 0.757 0.687; H 0.2 -0.757 0.587',
                     basis='6-31g', charge=1, spin=1, verbose=0)
        pairs = [(1, 0), (0, 1), (2, 1), (1, 2)]
        for m, cls in ((scf.RHF(mol), ssc.RHF), (dft.RKS(mol).set(xc='pbe'), ssc.RKS),
                       (scf.UHF(mol1), ssc.UHF)):
            m.run(conv_tol=1e-11)
            s = cls(m)
            s.cphf = True
            s.nuc_pair = pairs
            mo1 = s.solve_mo1()[0]
            terms = (s.make_dso(m.mol, m.make_rdm1()),
                     s.make_pso(m.mol, mo1, m.mo_coeff, m.mo_occ),
                     s.make_fcsd(pairs))
            for t in terms:
                t = numpy.asarray(t)
                scale = abs(t).max()
                self.assertLess(abs(t[1] - t[0].T).max(), 1e-4 * scale)
                self.assertLess(abs(t[3] - t[2].T).max(), 1e-4 * scale)


if __name__ == "__main__":
    print("Full Tests for the index order of SSC tensors")
    unittest.main()
