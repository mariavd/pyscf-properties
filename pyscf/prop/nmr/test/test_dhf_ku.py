"""Open-shell (Kramers-unrestricted) DHF: g, hyperfine tensors, shieldings."""
import io
import unittest
from unittest import mock

import numpy as np
from pyscf import gto, lib, scf
from pyscf.data import nist
from pyscf.prop import nmr
from pyscf.prop.nmr import dhf_ku


def nh2():
    return gto.M(atom='N 0 0 0; H 0 0.8 0.6; H 0 -0.8 0.6', basis='sto-3g',
                 spin=1, verbose=0)


class TestOpenShellDHF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = nh2()
        cls.obj = dhf_ku.PNMR(cls.mol)
        cls.obj.verbose = 0
        cls.obj.kernel()

    def test_closed_shell_code_refuses(self):
        with self.assertRaisesRegex(NotImplementedError, 'closed shells'):
            nmr.DHF(self.obj.mfs[2]).kernel()

    def test_references(self):
        e = [mf.e_tot for mf in self.obj.mfs]
        self.assertAlmostEqual(e[0], -54.85582951, 7)
        # the energy does not depend on the direction of the magnetisation
        self.assertLess(max(e) - min(e), 1e-7)
        self.assertLess(abs(self.obj.directions - np.eye(3)).max(), 1e-2)

    def test_g_tensor(self):
        g = self.obj.g
        self.assertLess(abs(g - np.diag(np.diag(g))).max(), 1e-6)
        shift = (np.diag(g) - 2) * 1e6
        self.assertTrue(np.allclose(shift, [-148.51, 4320.39, 615.82], atol=.05))

    def test_linear_in_the_direction(self):
        # a fourth determinant: its magnetisation, Zeeman and hyperfine
        # expectation values are those of one direction e of the effective spin
        mf = dhf_ku.reference(self.mol, np.ones(3))
        e = np.linalg.solve(self.obj.spin_tensor, dhf_ku.magnetisation(mf))
        self.assertAlmostEqual(np.linalg.norm(e), 1, 6)
        self.assertGreater(e.min(), .5)
        e1 = self.obj._response(mf).energy_derivative() * 4          # 2 / S
        self.assertLess(abs(e1 - self.obj.g.dot(e)).max(), 1e-6)
        a1 = dhf_ku.hyperfine_expectation(mf, 0) * 2    # 1 / S
        self.assertLess(abs(a1 - e.dot(self.obj.hfc_reduced[0])).max(), 1e-5)
        # the field that exerts no torque on it is along g^-T e, within the
        # accuracy to which a determinant is a state of an effective spin
        obj = dhf_ku._Response(mf)
        obj.verbose = 0
        f, _, info = obj.torque_free_response()
        # away from the principal axes a small field on the spin holds the
        # magnetisation (constrain_spin); with it the determinant is converged
        self.assertLess(info['scf_gradient_rest'], 1e-7)
        self.assertLess(info['scf_gradient_spin_rotation'], 1e-7)
        self.assertLess(np.linalg.norm(info['spin_constraint']), 1e-6)
        self.assertGreater(np.linalg.norm(info['spin_constraint']), 1e-12)
        ef = self.obj.g.T.dot(f)
        self.assertLess(abs(ef / np.linalg.norm(ef) - e).max(), 5e-4)

    def test_hyperfine(self):
        a = self.obj.hfc
        self.assertAlmostEqual(np.trace(a[0]) / 3, 56.9143, 3)
        self.assertAlmostEqual(np.trace(a[1]) / 3, -111.8009, 3)

    def test_soft_modes_and_solver(self):
        obj = self.obj.response(2)._with_setup()
        n = 2 * obj._shape[0] * obj._shape[1]
        h = np.array([obj.hessian(v) for v in np.eye(n)]).T
        self.assertLess(abs(h - h.T).max(), 1e-4)
        w, v = np.linalg.eigh((h + h.T) / 2)
        order = np.argsort(abs(w))
        # two spin rotations cost no energy, the next rotation 0.09 hartree
        self.assertLess(abs(w[order[1]]), 1e-6)
        self.assertGreater(abs(w[order[2]]), .05)
        modes, e = obj.soft_modes()
        soft = v[:,order[:2]]
        self.assertLess(abs(soft.dot(soft.T) - modes.dot(modes.T)).max(), 1e-3)
        rhs, _ = obj.rhs()
        torque = soft.T.dot(rhs.T)
        # a field across the magnetisation turns it, a field along it does not
        self.assertGreater(np.linalg.norm(torque[:,0]), .4)
        self.assertGreater(np.linalg.norm(torque[:,1]), .4)
        self.assertLess(np.linalg.norm(torque[:,2]), 1e-3)
        keep = order[2:]
        x_ref = v[:,keep].dot(v[:,keep].T.dot(rhs[1]) / w[keep])
        x, res = obj.solve(rhs[1], modes)
        self.assertLess(abs(x - x_ref).max(), 1e-6)

    def test_modes_are_not_spin_rotations(self):
        # One electron in the degenerate 2p shell. Turning the orbital costs no
        # energy, so the energies of the modes give no warning; the modes of
        # the determinants along y and z are not rotations of the spin.
        mol = gto.M(atom='F', charge=4, spin=1, basis='sto-3g', verbose=0)
        obj = dhf_ku.PNMR(mol)
        obj.verbose = 0
        obj.zero_field()
        soft = []
        check = dhf_ku._check_soft_modes
        with mock.patch.object(dhf_ku, '_check_soft_modes', lambda *args: soft.append(args)):
            for i in range(3):
                obj.response(i)._with_setup().soft_modes()
        self.assertLess(max(abs(w).max() for _, _, w in soft), 1e-8)
        for args in soft[1:]:
            with self.assertRaisesRegex(RuntimeError, 'not rotations of the spin'):
                check(*args)
        with self.assertRaisesRegex(RuntimeError, 'not rotations of the spin'):
            obj.kernel()

    def test_limits_of_the_mode_energies(self):
        obj = dhf_ku.PNMR(self.mol)
        obj.mfs, obj.reference_axes = self.obj.mfs, self.obj.reference_axes
        obj.verbose, obj.stdout = lib.logger.WARN, io.StringIO()
        obj.kernel()
        self.assertEqual(obj.stdout.getvalue(), '')
        self.assertLess(abs(obj.sigma - self.obj.sigma).max(), 1e-7)
        with mock.patch.object(dhf_ku, 'SOFT_MODE_WARN', 1e-12):
            obj.kernel()
        self.assertIn('Rotating the spin changes the energy', obj.stdout.getvalue())
        with mock.patch.object(dhf_ku, 'SOFT_MODE_MAX', 1e-12):
            with self.assertRaisesRegex(RuntimeError, 'raise pyscf.prop.nmr.dhf_ku.SOFT_MODE_MAX'):
                obj.kernel()

    def test_tilted_direction(self):
        obj = dhf_ku.PNMR(self.mol)
        with self.assertRaisesRegex(RuntimeError, 'kernel'):
            obj.tilted_direction_check()
        obj.mfs, obj.reference_axes = self.obj.mfs, self.obj.reference_axes
        obj.verbose, obj.stdout = lib.logger.NOTE, io.StringIO()
        obj.check_tilted = True
        obj.kernel()
        self.assertIn('Spin along a tilted direction', obj.stdout.getvalue())
        self.assertLess(abs(obj.sigma - self.obj.sigma).max(), 1e-7)
        r = obj.tilted
        self.assertAlmostEqual(r['spin_length'], 1, 6)
        self.assertLess(r['g'], 1e-6)
        self.assertLess(r['hfc'].max(), 1e-3)
        self.assertLess(r['sigma_orb'].max(), .2)
        self.assertLess(r['sigma_orb_relative'].max(), 5e-4)
        # errors of the tensors are found
        obj.verbose = 0
        unit = obj._hfc_unit()
        obj.g = obj.g + np.diag([1e-3, 0, 0])
        obj.hfc_reduced = obj.hfc_reduced + 1e-2 * np.diag([0, 1., 0])
        obj.sigma_orb = obj.sigma_orb + np.diag([0, 0, 5.])
        r = obj.tilted_direction_check()
        e = r['direction']
        self.assertAlmostEqual(r['g'], 1e-3 * e[0], 6)
        self.assertTrue(np.allclose(r['hfc'], abs(unit) * 1e-2 * e[1], rtol=1e-2))
        self.assertTrue(np.allclose(r['sigma_orb'], 5 / 3**.5, atol=.2))

    def test_determinants_together_or_alone(self):
        for i in range(3):
            obj = self.obj.response(i)
            f, mo1, info = obj.torque_free_response()
            self.assertLess(abs(f - self.obj.fields[i]).max(), 1e-10)
            self.assertLess(abs(mo1 - self.obj.mo1[i]).max(), 1e-7)

    def test_cache_follows_the_orbitals(self):
        mf = self.obj.mfs[0]
        obj = self.obj.response(0)
        f0 = obj.get_fock()
        self.assertLess(abs(f0 - obj.get_fock(mf.make_rdm1())).max(), 1e-12)
        c = mf.mo_coeff
        try:
            mf.mo_coeff = self.obj.mfs[1].mo_coeff
            f1 = obj.get_fock()
            self.assertLess(abs(f1 - obj.get_fock(mf.make_rdm1())).max(), 1e-12)
            self.assertGreater(abs(f1 - f0).max(), 1e-6)
        finally:
            mf.mo_coeff = c

    def test_orbital_shielding(self):
        s = self.obj.sigma_orb
        self.assertTrue(np.allclose(np.diag(s[0]), [307.863, -673.655, 130.716], atol=5e-3))
        self.assertLess(abs(s[0] - np.diag(np.diag(s[0]))).max(), 2e-2)
        for info in self.obj.info:
            self.assertLess(max(abs(x) for x in info['soft_mode_energies']), 1e-6)
            self.assertLess(info['residual_torque'], 1e-10)

    def test_curie_term(self):
        kt = nist.BOLTZMANN / nist.HARTREE2J * 298.15
        ref = -.75 / (6 * kt) * nist.ALPHA**2 * 1e6 * np.einsum(
            'bu,kuv->kbv', self.obj.g, self.obj.hfc_reduced)
        self.assertLess(abs(ref - self.obj.sigma_curie).max(), 1e-8)
        self.assertAlmostEqual(np.trace(self.obj.sigma_curie[0]) / 3, -20837.31, 1)
        self.assertAlmostEqual(np.trace(self.obj.sigma_curie[1]) / 3, 2959.61, 1)

    def test_nonrelativistic_limit(self):
        # with 16 c the orbital part is the unrestricted Hartree-Fock shielding
        uhf = scf.UHF(self.mol).run(conv_tol=1e-12)
        ref = nmr.UHF(uhf)
        ref.verbose = 0
        ref = ref.kernel()
        # PySCF 2.13-2.15 removes small-component functions by an overlap
        # cutoff that scales with 1/c^2; switch it off where it exists
        cut = {'remove_overlap_zero_eigenvalue': False} \
            if hasattr(scf.hf, 'remove_overlap_zero_eigenvalue') else {}
        with lib.temporary_env(lib.param, LIGHT_SPEED=lib.param.LIGHT_SPEED * 16), \
                lib.temporary_env(scf.hf, **cut):
            obj = dhf_ku.PNMR(self.mol)
            obj.verbose = 0
            obj.uhf = uhf
            obj.kernel()
        self.assertLess(abs(obj.sigma_orb - ref).max(), 2e-2)
        self.assertLess(abs(obj.g - 2 * np.eye(3)).max(), 1e-4)

    def test_rotated_molecule(self):
        # the determinants are magnetised along the principal axes of
        # g g^T, so all tensors turn with the molecule
        c, s = np.cos(0.7), np.sin(0.7)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]).dot(
            np.array([[1., 0, 0], [0, c, s], [0, -s, c]]))
        mol = self.mol.copy()
        mol.set_geom_(self.mol.atom_coords().dot(r.T), unit='Bohr')
        obj = dhf_ku.PNMR(mol)
        obj.verbose = 0
        obj.kernel()
        ref = self.obj
        self.assertGreater(abs(obj.reference_axes - np.eye(3)).max(), 0.1)
        self.assertLess(abs(obj.g - r.dot(ref.g).dot(r.T)).max(), 1e-6)
        for k in range(mol.natm):
            self.assertLess(abs(obj.hfc[k] - r.dot(ref.hfc[k]).dot(r.T)).max(), 1e-5)
            self.assertLess(abs(obj.sigma_orb[k] - r.dot(ref.sigma_orb[k]).dot(r.T)).max(), 1e-3)
            self.assertLess(abs(obj.sigma_curie[k] - r.dot(ref.sigma_curie[k]).dot(r.T)).max(), 1e-2)
        # along x, y, z instead, the error is of the order of 1e-5 in g
        lab = dhf_ku.PNMR(mol)
        lab.verbose = 0
        lab.axes = 'lab'
        lab.zero_field()
        self.assertLess(abs(lab.g - obj.g).max(), 2e-4)

    def test_shifted_molecule(self):
        # London orbitals: nothing depends on where the molecule is. This
        # needs the Coulomb term of giao_density_coulomb, the energy
        # derivative for g and the gauge of the spin-rotation component.
        mol = self.mol.copy()
        mol.set_geom_(self.mol.atom_coords() + np.array([3., -4., 5.]), unit='Bohr')
        obj = dhf_ku.PNMR(mol)
        obj.verbose = 0
        obj.kernel()
        ref = self.obj
        self.assertLess(abs(obj.g - ref.g).max(), 1e-8)
        self.assertLess(abs(obj.hfc - ref.hfc).max(), 1e-5)
        self.assertLess(abs(obj.sigma_orb - ref.sigma_orb).max(), 1e-4)
        self.assertLess(abs(obj.sigma_curie - ref.sigma_curie).max(), 1e-3)
        # the expectation value of the Zeeman operator with a common origin
        # is far from it in this basis
        e1 = dhf_ku.unmix(obj.directions, [dhf_ku.zeeman_expectation(mf) for mf in obj.mfs]).T * 4
        self.assertGreater(abs(e1 - obj.g).max(), 1e-3)

    def test_density_coulomb_term(self):
        # adjoint of the Coulomb term that nmr.dhf has, and zero for a
        # closed shell
        from pyscf.prop.nmr import dhf as dhf_nmr
        mf = self.obj.mfs[2]
        dm = mf.make_rdm1()
        rng = np.random.default_rng(3)
        x = rng.normal(size=dm.shape) + 1j * rng.normal(size=dm.shape)
        x = x + x.conj().T
        a = np.einsum('xij,ji->x', dhf_nmr._call_giao_vhf1(self.mol, dm)[0], x)
        b = np.einsum('xij,ji->x', dhf_ku.giao_density_coulomb(self.mol, x), dm)
        self.assertLess(abs(a - b).max(), 1e-10)
        he = gto.M(atom='Li 0 0 0; H 0.3 0.4 1.5', basis='sto-3g', verbose=0)
        mf = scf.DHF(he).run(conv_tol=1e-12)
        self.assertLess(abs(dhf_ku.giao_density_coulomb(he, mf.make_rdm1())).max(), 1e-10)
        self.assertLess(abs(dhf_ku.rmb_coulomb_correction(he, mf.make_rdm1())).max(), 1e-10)
        s01 = dhf_ku.ket_derivative_overlap(self.mol)
        s10 = dhf_nmr.make_s10(self.mol, None, 'RMB')
        self.assertLess(abs(s01 + s01.conj().transpose(0, 2, 1) - s10).max(), 1e-12)

    def test_one_electron_atom(self):
        # g of a hydrogen-like ion is 2 (1 + 2 sqrt(1 - Z^2 alpha^2)) / 3
        # (Breit), and the Coulomb and exchange terms of the field-dependent
        # basis must cancel: this needs rmb_coulomb_correction. Away from
        # the origin, so that the London phases matter.
        basis = {'N': [[0, [0.98 * 2.2**k, 1.0]] for k in range(20)]}
        mol = gto.M(atom='N 0.3 -0.2 0.5', basis=basis, charge=6, spin=1, verbose=0)
        exact = 2 * (1 + 2 * np.sqrt(1 - (7 / lib.param.LIGHT_SPEED)**2)) / 3
        cut = {'remove_overlap_zero_eigenvalue': False} \
            if hasattr(scf.hf, 'remove_overlap_zero_eigenvalue') else {}
        with lib.temporary_env(scf.hf, **cut):
            for mb in ('RMB', 'RKB'):
                obj = dhf_ku.PNMR(mol)
                obj.verbose = 0
                obj.mb = mb
                obj.axes = 'lab'
                obj.zero_field()
                self.assertLess(abs(obj.g - exact * np.eye(3)).max(), 1e-8)

    def test_density_response(self):
        dm1, w = self.obj.density_response()
        self.assertLess(abs(w - np.eye(3)).max(), 1e-2)
        self.assertLess(abs(dm1 - dm1.conj().transpose(0, 2, 1)).max(), 1e-12)


class TestHigherSpin(unittest.TestCase):
    """S = 1 (CH2) and S = 3/2 (N atom): the high-spin determinant, with g
    and the hyperfine tensors per unit of S and the factor S(S+1)"""
    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom='C 0 0 0; H 0 0.98 0.42; H 0 -0.98 0.42', basis='sto-3g',
                        spin=2, verbose=0)
        cls.obj = dhf_ku.PNMR(cls.mol)
        cls.obj.verbose = 0
        cls.obj.kernel()

    def test_triplet(self):
        obj = self.obj
        self.assertAlmostEqual(obj.mfs[0].e_tot, -38.44675258, 7)
        self.assertTrue(np.allclose((np.diag(obj.g) - 2) * 1e6, [19.52, -109.45, 54.92], atol=.05))
        self.assertAlmostEqual(np.trace(obj.hfc[0]) / 3, 360.3384, 2)
        self.assertAlmostEqual(np.trace(obj.hfc[1]) / 3, -76.3224, 2)
        kt = nist.BOLTZMANN / nist.HARTREE2J * 298.15
        ref = -1 * 2 / (6 * kt) * nist.ALPHA**2 * 1e6 * np.einsum(
            'bu,kuv->kbv', obj.g, obj.hfc_reduced)
        self.assertLess(abs(ref - obj.sigma_curie).max(), 1e-8)
        self.assertAlmostEqual(np.trace(obj.sigma_curie[0]) / 3 * 1e-3, -101.0820, 3)

    def test_zero_field_splitting(self):
        # the determinants differ in energy, E_u - mean = S (S - 1/2) D_uu,
        # and turning the spin of determinant u towards v costs
        # (E_v - E_u) sin^2: the Hessian values of the spin rotations
        obj = self.obj
        e = np.array([mf.e_tot for mf in obj.mfs])
        self.assertGreater(e.max() - e.min(), 2e-8)
        self.assertLess(abs(obj.zfs.sum()), 1e-12)
        self.assertLess(abs(obj.zfs * .5 - (e - e.mean())).max(), 1e-14)
        for u in range(3):
            ref = sorted(2 * (e[v] - e[u]) for v in range(3) if v != u)
            self.assertLess(abs(np.sort(obj.info[u]['soft_mode_energies']) - ref).max(), 5e-9)
        # none for a doublet
        self.assertIsNone(dhf_ku.PNMR(nh2()).zero_field_splitting())

    def test_triplet_nonrelativistic_limit(self):
        from pyscf.prop import hfc
        uhf = scf.UHF(self.mol).run(conv_tol=1e-12)
        ref = nmr.UHF(uhf)
        ref.verbose = 0
        ref = ref.kernel()
        # Fermi-contact and dipolar terms per unit of S, with g_e
        a_ref = np.array(hfc.uhf.make_fcdip(hfc.uhf.HFC(uhf), uhf.make_rdm1(), range(3)))
        cut = {'remove_overlap_zero_eigenvalue': False} \
            if hasattr(scf.hf, 'remove_overlap_zero_eigenvalue') else {}
        with lib.temporary_env(lib.param, LIGHT_SPEED=lib.param.LIGHT_SPEED * 16), \
                lib.temporary_env(scf.hf, **cut):
            obj = dhf_ku.PNMR(self.mol)
            obj.verbose = 0
            obj.uhf = uhf
            obj.kernel()
        self.assertLess(abs(obj.sigma_orb - ref).max(), 2e-2)
        self.assertLess(abs(obj.g - 2 * np.eye(3)).max(), 1e-4)
        self.assertLess(abs(obj.hfc * (nist.G_ELECTRON / 2) - a_ref).max(), 2e-2)
        self.assertGreater(abs(a_ref).max(), 400)

    def test_triplet_shifted_molecule(self):
        mol = self.mol.copy()
        mol.set_geom_(self.mol.atom_coords() + np.array([3., -4., 5.]), unit='Bohr')
        obj = dhf_ku.PNMR(mol)
        obj.verbose = 0
        obj.kernel()
        ref = self.obj
        self.assertLess(abs(obj.g - ref.g).max(), 1e-7)
        self.assertLess(abs(obj.hfc - ref.hfc).max(), 1e-5)
        self.assertLess(abs(obj.sigma_orb - ref.sigma_orb).max(), 1e-4)
        self.assertLess(abs(obj.sigma_curie - ref.sigma_curie).max(), 1e-2)

    def test_quartet_atom(self):
        mol = gto.M(atom='N 0.3 -0.2 0.5', basis='sto-3g', spin=3, verbose=0)
        obj = dhf_ku.PNMR(mol)
        obj.verbose = 0
        obj.kernel()
        self.assertLess(abs(obj.g - obj.g[0, 0] * np.eye(3)).max(), 1e-9)
        self.assertAlmostEqual((obj.g[0, 0] - 2) * 1e6, -136.29, 1)
        self.assertLess(abs(obj.zfs).max(), 1e-10)
        kt = nist.BOLTZMANN / nist.HARTREE2J * 298.15
        ref = -1.5 * 2.5 / (6 * kt) * nist.ALPHA**2 * 1e6 * np.einsum(
            'bu,kuv->kbv', obj.g, obj.hfc_reduced)
        self.assertLess(abs(ref - obj.sigma_curie).max(), 1e-8)


if __name__ == '__main__':
    print('Tests for open-shell DHF magnetic properties')
    unittest.main()
