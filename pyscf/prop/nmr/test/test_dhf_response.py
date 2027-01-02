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


def converge(mf, conv_tol_grad=1e-7):
    mf.run(conv_tol=1e-12, conv_tol_grad=conv_tol_grad)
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

    def test_time_reversal_broken_reference(self):
        # H2 at 4 bohr, spin = 0: a determinant with opposite spins on the
        # two atoms passes every count-based check. The closed-shell
        # response then returns -4983 ppm (RMB) or -3e7 ppm (RKB, common
        # origin). Found by an outside review, 27 December 2026.
        from pyscf.prop.nmr import dhf_ku, dks
        ok = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='B', basis='sto-3g', verbose=0)
        mol = gto.M(atom='H 0 0 0; H 0 0 4', unit='B', basis='sto-3g', verbose=0)
        uhf = scf.UHF(mol).run(np.array([np.diag([1., 0.]), np.diag([0., 1.])]),
                               conv_tol=1e-12)
        start = dhf_ku.magnetised_guess(mol, [0, 0, 1], uhf=uhf)
        for method in ('DHF', 'DKS'):
            def reference(m, dm0=None):
                mf = scf.dhf.DHF(m) if method == 'DHF' else dft.dks.UDKS(m)
                if method == 'DKS':
                    mf.xc = 'lda,vwn'
                    mf.grids.level = 1
                mf.run(dm0, conv_tol=1e-12, conv_tol_grad=1e-8)
                self.assertTrue(mf.converged)
                return mf
            new = nmr.DHF if method == 'DHF' else nmr.DKS
            with self.subTest(method=method):
                good = reference(ok)
                self.assertLess(dhf.time_reversal_defect(good), 1e-9)
                # independent of a unitary mixing of the occupied pair
                c = good.mo_coeff[:,good.mo_occ > 0] @ np.array([[1, 1j], [1j, 1]]) / 2**.5
                self.assertLess(dhf.time_reversal_defect(good, c @ c.conj().T), 1e-9)
                self.assertTrue(np.isfinite(new(good).kernel()).all())
                broken = reference(mol, start)
                self.assertGreater(dhf.time_reversal_defect(broken), 1.)
                for mb, orig in (('RMB', None), ('RKB', (0., 0., 0.))):
                    obj = new(broken)
                    obj.mb, obj.gauge_orig = mb, orig
                    with self.assertRaisesRegex(RuntimeError, 'time-reversal'):
                        obj.kernel()
                    # direct solver call
                    with self.assertRaisesRegex(RuntimeError, 'time-reversal'):
                        obj.solve_mo1()

    def test_unconverged_response_is_an_error(self):
        mf = self.mf
        obj = mf.NMR()
        n = mf.mo_coeff.shape[1]
        nocc = int(mf.mo_occ.sum())
        h1 = np.random.default_rng(0).normal(size=(3, n, nocc)) + 0j
        s1 = np.zeros_like(h1)
        for bad in (lambda x: np.full(x.size, np.nan + 0j),      # not finite
                    lambda x: 50 * abs(x).ravel()):               # not linear
            with self.assertRaisesRegex(RuntimeError, 'not converged'):
                dhf._solve_withs1_real(bad, mf.mo_energy, mf.mo_occ, h1, s1,
                                       max_cycle=2, tol=1e-9)
        with self.assertRaisesRegex(RuntimeError, 'not converged'):
            obj.solve_mo1(with_cphf=lambda x: 50 * abs(x).ravel())

    def test_lockstep_gmres(self):
        # Same solutions and the same number of steps as separate GMRES
        # solutions, with one operator call per step for all right-hand
        # sides; also with restarts.
        from scipy.sparse.linalg import LinearOperator, gmres
        rng = np.random.default_rng(1)
        n = 120
        a = np.eye(n) + .04 * rng.normal(size=(n, n))
        b = rng.normal(size=(4, n))
        b[1] = 0
        b[2] *= 1e-5
        for restart in (100, 6):
            calls = []

            def matvec(x, idx):
                calls.append(len(x))
                self.assertEqual(len(x), len(idx))
                return x @ a.T
            x, info = dhf._gmres_lockstep(matvec, b, 1e-10, restart, 200)
            self.assertFalse(info.any())
            np.testing.assert_array_equal(x[1], 0)
            resid = np.linalg.norm(x @ a.T - b, axis=1)
            self.assertTrue((resid <= 1.01e-10 * np.linalg.norm(b, axis=1)).all())
            steps = []
            for k in (0, 2, 3):
                count = [0]

                def one(v):
                    count[0] += 1
                    return a @ v
                op = LinearOperator((n, n), matvec=one, dtype=float)
                ref = gmres(op, b[k], rtol=1e-10, atol=0, restart=restart,
                            maxiter=200)[0]
                np.testing.assert_allclose(x[k], ref, atol=1e-9 * abs(ref).max())
                steps.append(count[0])
            self.assertLessEqual(len(calls), max(steps))
            # from an approximate solution, until the recomputed residual is small
            x, info = dhf._gmres_lockstep(matvec, b, 1e-10, restart, 200, x0=x*(1+1e-6))
            self.assertFalse(info.any())
            resid = np.linalg.norm(x @ a.T - b, axis=1)
            self.assertTrue((resid <= 1.01e-10 * np.linalg.norm(b, axis=1)).all())
        info = dhf._gmres_lockstep(lambda x, idx: x * np.nan, b)[1]
        self.assertEqual(list(info), [-1, 0, -1, -1])

    def test_field_directions_together(self):
        mf = self.mf
        obj = mf.NMR()
        vind = obj.gen_vind(mf, mf.mo_coeff, mf.mo_occ)
        n = mf.mo_coeff.shape[1] * mf.mol.nelectron
        sizes = []

        def count(x):
            sizes.append(x.size // n)
            return vind(x)
        mo1 = obj.solve_mo1(with_cphf=count)[0]
        self.assertEqual(sizes[0], 3)
        self.assertEqual(sizes[-1], 3)
        self.assertLess(len(sizes), 20)
        self.assertGreater(np.mean(sizes), 2)
        self.assertLess(abs(mo1 - obj.solve_mo1()[0]).max(), 1e-9 * abs(mo1).max())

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
            # A gradient of 1e-7 leaves errors of 4e-3 ppm, which cancel only
            # if both orientations stop at the same SCF iteration.
            obj = converge(scf.dhf.DHF(mol), conv_tol_grad=1e-9).NMR()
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

    @unittest.skipUnless(os.environ.get('PYSCF_SLOW_TESTS'), 'slow; set PYSCF_SLOW_TESTS=1')
    def test_hof_against_respect(self):
        # External reference: ReSpect 5.2.0-beta.13, mDHF, RMB with London
        # orbitals, uncontracted cc-pVDZ, point nuclei, all (SS|SS) integrals
        # (E = -174.895136794624 hartree; 21 December 2026). ReSpect prints
        # Sigma(mu,B): rows are the nuclear moment, columns the field; PySCF
        # returns the field index first. ReSpect uses 1/alpha =
        # 137.035999074. The two programs agree within 0.004 ppm in every
        # element of this bent molecule, whose tensors are not symmetric.
        respect = np.array([
            [[339.3828721407, -73.7860296736, 0.],
             [-86.6097827412, -547.7513580952, 0.],
             [0., 0., 74.0039493863]],      # O
            [[488.7332793501, 2.6554024742, 0.],
             [30.0137094788, 299.6248489635, 0.],
             [0., 0., -64.3533163306]],     # F
            [[27.6004095105, -3.1337024398, 0.],
             [-7.4366761580, 13.0823257538, 0.],
             [0., 0., 27.2584114515]]])     # H
        mol = gto.M(atom='O 0 0 0; F 1.435 0 0; H -0.126088 0.957736 0',
                    basis='unc-cc-pvdz', verbose=0)
        with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12):
            mf = converge(scf.dhf.DHF(mol))
            self.assertEqual(mf.mo_coeff.shape[1], 2*mol.nao_2c())
            self.assertAlmostEqual(mf.e_tot, -174.895136794624, 7)
            obj = mf.NMR()
            obj.conv_tol = 1e-10
            sigma = obj.kernel()
        np.testing.assert_allclose(sigma.transpose(0, 2, 1), respect,
                                   atol=1e-2, rtol=0)


if __name__ == '__main__':
    unittest.main()
