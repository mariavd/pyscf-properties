#!/usr/bin/env python
'''Unrestricted spin-spin couplings against finite nuclear moments.

In an open shell a spin-dependent perturbation (Fermi contact, spin dipole)
changes the alpha and beta densities by different amounts, so the charge
density responds and the induced potential has a Coulomb term. The contact
term is checked here against a mixed second difference of UHF energies with
the contact operators of two nuclei in the Hamiltonian (spin along z).
'''
import unittest
import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.prop.ssc import rhf as rhf_ssc, uhf as uhf_ssc


def _scf(mol, h1=None, dm0=None):
    mf = scf.UHF(mol)
    if h1 is not None:
        h0 = scf.hf.get_hcore(mol)
        mf.get_hcore = lambda *args: np.array([h0 + h1, h0 - h1])
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9, 300
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


class TestUnrestrictedCouplings(unittest.TestCase):
    def test_contact_term_doublet(self):
        mol = gto.M(atom='N 0 0 0.1; H 0 0.8 -0.5; H 0 -0.8 -0.5',
                    basis='sto-3g', spin=1, verbose=0)
        mf = _scf(mol)
        dm0 = mf.make_rdm1()
        obj = uhf_ssc.SSC(mf)
        obj.verbose = 0
        obj.cphf = True
        obj.conv_tol = 1e-12
        obj.max_cycle_cphf = 200
        x = 1e-4
        for pair in ((0, 1), (1, 2)):
            ana = obj.make_fc([pair])[0][2, 2] / nist.ALPHA**2**2
            # s_z times the contact operator of rhf_ssc
            hk, hl = (-.5 * rhf_ssc._get_integrals_fc(mol, ia) for ia in pair)
            e = lambda s, t: _scf(mol, x * (s*hk + t*hl), dm0).e_tot
            num = (e(1, 1) - e(1, -1) - e(-1, 1) + e(-1, -1)) / (4*x*x)
            self.assertAlmostEqual(ana / num, 1, 3)


if __name__ == '__main__':
    unittest.main()
