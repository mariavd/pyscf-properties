"""Four-component shielding checks independent of fingerprint regressions."""
import os
import unittest
from unittest import mock

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.data import nist
from pyscf.prop import nmr
from pyscf.prop.nmr import dhf


def hf_molecule(shift=(0., 0., 0.)):
    shift = np.asarray(shift)
    return gto.M(atom=[('H', shift + [0., 0., .917]), ('F', shift)],
                 basis='sto-3g', verbose=0)


def converge(mf):
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-7)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return mf


class TestDHFResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mf = converge(scf.DHF(hf_molecule()))

    def test_unsupported_models(self):
        mol = self.mf.mol
        with self.assertRaisesRegex(NotImplementedError, 'DKS'):
            nmr.DHF(dft.DKS(mol)).kernel()
        for attr, value, msg in [('with_gaunt', True, 'Gaunt'),
                                 ('with_breit', True, 'Breit'),
                                 ('with_ssss', False, 'SS')]:
            with self.subTest(attr=attr), lib.temporary_env(self.mf, **{attr: value}):
                with self.assertRaisesRegex(NotImplementedError, msg):
                    self.mf.NMR().kernel()
        for fn in (dhf.make_h10rkb, dhf.make_h10rmb, dhf.make_h10giao):
            with self.assertRaisesRegex(NotImplementedError, 'Gaunt'):
                fn(mol, self.mf.make_rdm1(), with_gaunt=True)
        with lib.temporary_env(self.mf, converged=False):
            with self.assertRaisesRegex(RuntimeError, 'converged'):
                self.mf.NMR().kernel()

    def test_invalid_balance_and_response(self):
        obj = self.mf.NMR()
        obj.mb = 'RBM'
        with self.assertRaisesRegex(ValueError, 'balance'):
            obj.kernel()
        obj.mb = 'rkb'
        obj.gauge_orig = (0., 0., 0.)
        with self.assertRaisesRegex(ValueError, 'shape'):
            obj.kernel(mo1=np.zeros((3, 1, 1)))
        u = np.full((3, len(self.mf.mo_occ), obj.mol.nelectron), np.nan)
        with self.assertRaisesRegex(FloatingPointError, 'Non-finite'):
            obj.kernel(mo1=u)

    def test_unbalanced_spectrum(self):
        # Dropping only small-component directions can leave the occupied
        # columns at nmo//2 even though the electronic branch starts earlier.
        mf = self.mf
        e = mf.mo_energy.copy()
        e[len(e)//2-2:len(e)//2] = -1.
        with lib.temporary_env(mf, mo_energy=e):
            with self.assertRaisesRegex(ValueError, 'Unbalanced'):
                mf.NMR().kernel()
        occ = mf.mo_occ.copy()
        occ[0], occ[len(e)//2] = 1, 0
        with self.assertRaisesRegex(ValueError, 'negative-energy'):
            mf.NMR().solve_mo1(mo_occ=occ)

    def test_rectangular_and_reordered(self):
        # Remove a virtual Kramers pair from each end of the spectrum.
        mf = converge(scf.DHF(gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)))
        obj = mf.NMR()
        keep = np.arange(2, len(mf.mo_occ)-2)
        c, e, occ = mf.mo_coeff[:,keep], mf.mo_energy[keep], mf.mo_occ[keep]
        u = obj.solve_mo1(e, c, occ)[0]
        self.assertEqual(u.shape, (3, len(keep), 2))
        padded = np.zeros((3, len(mf.mo_occ), 2), complex)
        padded[:,keep] = u
        expected = dhf.para(mf.mol, padded, mf.mo_coeff, mf.mo_occ)
        with self.assertRaisesRegex(ValueError, 'mo_energy'):
            dhf.para(mf.mol, u, c, occ)
        # Permute both virtual sectors while retaining occupied order.
        order = np.arange(len(keep))
        order[0], order[-1] = order[-1], order[0]
        parts = obj.para(mo10=u[:,order], mo_coeff=c[:,order],
                         mo_occ=occ[order], mo_energy=e[order])
        np.testing.assert_allclose(parts, expected, atol=1e-12)
        np.testing.assert_allclose(sum(parts[1:]), parts[0], atol=1e-12)
        sigma = obj.kernel()[0]
        np.testing.assert_allclose(sigma, np.eye(3)*np.trace(sigma)/3, atol=1e-6)

    def test_origin_restoration(self):
        mol = self.mf.mol
        obj = self.mf.NMR()
        obj.gauge_orig = (.3, -.7, 1.)
        with mol.with_common_origin((1., 2., 3.)), mol.with_rinv_origin((4., 5., 6.)):
            saved = mol._env.copy()
            for obj.mb in ('RKB', 'RMB'):
                obj.cphf = False
                obj.kernel()
                np.testing.assert_array_equal(mol._env, saved)
            with mock.patch.object(mol, 'intor', side_effect=RuntimeError('integral')):
                for fn in (obj.dia, obj.get_fock, obj.get_ovlp):
                    with self.assertRaisesRegex(RuntimeError, 'integral'):
                        fn()
                    np.testing.assert_array_equal(mol._env, saved)

    def test_giao_translation_and_axial_symmetry(self):
        obj = self.mf.NMR()
        sigma = obj.kernel()
        shifted = converge(scf.DHF(hf_molecule((2.1, -.4, .903))))
        np.testing.assert_allclose(shifted.NMR().kernel(), sigma, atol=3e-5, rtol=0)
        for t in sigma:
            np.testing.assert_allclose(t, np.diag([t[0,0], t[0,0], t[2,2]]),
                                       atol=3e-5, rtol=0)
        # First-order orthonormality in the moving basis.
        co = self.mf.mo_coeff[:,self.mf.mo_occ > 0]
        s1 = co.conj().T @ obj.get_ovlp() @ co
        u = obj.mo10[:,self.mf.mo_occ > 0]
        np.testing.assert_allclose(u + u.conj().transpose(0,2,1) + s1, 0, atol=1e-10)

    def test_rkb_common_origin_finite_field(self):
        # The RKB/CGO basis is fixed and the explicit mixed term vanishes.
        # Compare CPHF to two field-perturbed SCFs using the same AO operators.
        mf = self.mf
        mol = mf.mol
        obj = mf.NMR()
        obj.mb = 'RKB'
        obj.gauge_orig = (0., 0., 0.)
        obj.shielding_nuc = [1]  # F
        obj.conv_tol = 1e-10
        sigma = obj.kernel()[0, 0, 0]
        np.testing.assert_array_equal(obj.dia(), 0.)
        h0 = mf.get_hcore()
        hx = obj.get_fock()[0]
        with mol.with_rinv_origin(mol.atom_coord(1)):
            ls = .5 * mol.intor('int1e_sa01sp_spinor', 3)[0]
        n = mol.nao_2c()

        def moment(field):
            # A magnetic field breaks time-reversal symmetry. Use the
            # Kramers-unrestricted solver explicitly: scf.DHF returns the
            # Kramers-restricted RDHF for closed shells in newer PySCF.
            pert = scf.dhf.DHF(mol)
            pert.get_hcore = lambda *args: h0 + field * hx
            pert.conv_tol = 1e-13
            pert.conv_tol_grad = 1e-9
            pert.kernel(dm0=mf.make_rdm1())
            self.assertTrue(pert.converged)
            return 2 * np.trace(ls @ pert.make_rdm1()[n:, :n]).real

        h = 1e-3
        fd = (moment(h) - moment(-h)) / (2*h) * nist.ALPHA**2 * 1e6
        self.assertAlmostEqual(fd, sigma, delta=.01)

    def test_nonrelativistic_limit(self):
        # Hold the ppm prefactor fixed. Retain the same small-component
        # basis as its overlap decreases with 1/c^2.
        ref = converge(scf.RHF(hf_molecule()))
        nr = nmr.RHF(ref).kernel().trace(axis1=1, axis2=2)/3
        shifts = []
        # PySCF >= 2.13 removes overlap eigenvalues below 1e-6. The SS block
        # scales as 1/c**2, so scaling c would drop small-component functions
        # and give wrong DHF occupations. Keep the full RKB space here until
        # that is fixed in PySCF core.
        for k in (1, 2, 4):
            with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12), \
                 lib.temporary_env(lib.param, LIGHT_SPEED=k/nist.ALPHA):
                mf = converge(scf.DHF(hf_molecule()))
                self.assertEqual(mf.mo_coeff.shape[1], 2*mf.mol.nao_2c())
                iso = mf.NMR().kernel().trace(axis1=1, axis2=2)/3
                shifts.append((iso-nr)*k**2)
        self.assertGreater(abs(shifts[0][1]), .1)
        for delta in shifts[1:]:
            np.testing.assert_allclose(delta, shifts[0], rtol=.02, atol=1e-3)

    def test_bent_molecule_rotation(self):
        # The DHF induced potential is only R-linear. A complex Krylov solve
        # stalled for non-linear molecules (errors of ppm, orientation
        # dependent). Check rotational covariance and the CPHF residual on
        # bent HOF: sigma(Q r) = Q sigma(r) Q^T, signed off-diagonals included.
        geom = np.array([[0., 0., 0.], [1.435, 0., 0.], [-.126088, .957736, 0.]])
        ax = np.array([.3, -.5, .8]); ax /= np.linalg.norm(ax)
        th = 1.1
        k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        q = np.eye(3) + np.sin(th)*k + (1-np.cos(th))*k@k

        def shielding(xyz):
            mol = gto.M(atom=list(zip(('O', 'F', 'H'), xyz)), basis='sto-3g',
                        verbose=0)
            obj = converge(scf.dhf.DHF(mol)).NMR()
            obj.conv_tol = 1e-10
            return obj.kernel()

        sigma = shielding(geom)
        self.assertGreater(abs(sigma[0, 0, 1]), 1.)
        rotated = shielding(geom @ q.T)
        np.testing.assert_allclose(rotated, q @ sigma @ q.T, atol=2e-4, rtol=0)

    @unittest.skipUnless(os.environ.get('PYSCF_SLOW_TESTS'), 'slow; set PYSCF_SLOW_TESTS=1')
    def test_nonrelativistic_limit_ccpvdz(self):
        # Same check in a polarised basis, RMB with London orbitals. The
        # values reproduce k**2 (sigma - sigma_RHF) = 2.0279, 2.0330, 2.0343
        # ppm for F at k = 1, 2, 4.
        mol = gto.M(atom='H 0 0 .917; F 0 0 0', basis='cc-pvdz', verbose=0)
        ref = converge(scf.RHF(mol))
        obj = nmr.RHF(ref)
        obj.conv_tol = 1e-10
        nr = obj.kernel().trace(axis1=1, axis2=2)/3
        shifts = []
        for k in (1, 2, 4):
            with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12), \
                 lib.temporary_env(lib.param, LIGHT_SPEED=k/nist.ALPHA):
                mf = converge(scf.dhf.DHF(mol))
                self.assertEqual(mf.mo_coeff.shape[1], 2*mol.nao_2c())
                obj = mf.NMR()
                obj.conv_tol = 1e-10
                shifts.append((obj.kernel().trace(axis1=1, axis2=2)/3 - nr)*k**2)
        np.testing.assert_allclose(shifts[0], [.13407, 2.02788], atol=2e-4)
        for delta in shifts[1:]:
            np.testing.assert_allclose(delta, shifts[0], rtol=.005, atol=2e-4)


if __name__ == '__main__':
    unittest.main()
