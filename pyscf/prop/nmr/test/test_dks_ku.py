"""Open-shell (Kramers-unrestricted) DKS: g, hyperfine tensors, shieldings."""
import unittest

import numpy as np
from pyscf import gto, scf
from pyscf.prop import nmr
from pyscf.prop.nmr import dhf_ku, dks_ku
from pyscf.prop.nmr import dks as dks_nmr

try:
    import mcfun  # noqa: F401
    HAVE_MCFUN = True
except ImportError:
    HAVE_MCFUN = False

CASES = [('lda,vwn', 'ncol', 'betasigma'), ('lda,vwn', 'ncol', 'sigma')]
if HAVE_MCFUN:        # slow: one case
    CASES += [('pbe0', 'mcol', 'betasigma')]


def nh2(shift=(0, 0, 0)):
    xyz = np.array([[0, 0, 0], [0, 0.8, 0.6], [0, -0.8, 0.6]]) + np.asarray(shift)
    return gto.M(atom=[('N', xyz[0]), ('H', xyz[1]), ('H', xyz[2])], basis='sto-3g',
                 spin=1, verbose=0)


def magnetised(mol, xc, collinear, spin_density, direction=(1, 2, 3)):
    '''A determinant with a spin density in a general direction; a few
    iterations are enough for tests of the integration.'''
    mf = dks_ku.scf_object(mol, xc, collinear, spin_density, grids_level=1)
    mf.max_cycle = 3
    mf.kernel(dhf_ku.magnetised_guess(mol, direction))
    return mf


class TestFunctional(unittest.TestCase):
    def test_locally_collinear_lda_is_multicollinear_lda(self):
        if not HAVE_MCFUN:
            self.skipTest('mcfun is not installed')
        rng = np.random.default_rng(0)
        ngrids = 200
        n = 10**rng.uniform(-4, 1, ngrids)
        zeta = 10**rng.uniform(-8, -2, ngrids)
        u = rng.standard_normal((3, ngrids))
        rho = np.zeros((4, 1, ngrids))
        rho[0,0], rho[1:,0] = n, n * zeta * u / np.linalg.norm(u, axis=0)
        a, b = dks_ku.NumInt(), dks_ku.NumInt()
        a.collinear, b.collinear = 'ncol', 'mcol'
        ea, va, fa = a.eval_tm('lda,vwn', rho, 2)
        eb, vb, fb = b.eval_tm('lda,vwn', rho, 2)
        self.assertLess(abs(ea / eb - 1).max(), 1e-12)
        self.assertLess((abs(va - vb).max(axis=(0, 1)) / abs(vb[0,0])).max(), 1e-12)
        scale = abs(fb).max(axis=(0, 1, 2, 3))
        self.assertLess((abs(fa - fb).max(axis=(0, 1, 2, 3)) / scale).max(), 1e-9)

    def test_number_of_spin_directions(self):
        # few directions at points with a small spin polarization
        if not HAVE_MCFUN:
            self.skipTest('mcfun is not installed')
        mf = magnetised(nh2(), 'lda,vwn', 'ncol', 'betasigma')
        mol, ni = mf.mol, mf._numint
        dm = mf.make_rdm1()
        rho = np.concatenate([ni.density(mol, ao, dm, mask, 'GGA') for ao, mask, w, x
                              in ni.block_loop(mol, mf.grids, len(dm), 1, with_s=True)], axis=-1)
        use = np.where(rho[0,0] > 1e-9)[0][::80]
        # the second half has a larger spin polarization, up to 0.87
        rho, weight = np.concatenate([rho[...,use]] * 2, axis=-1), np.tile(mf.grids.weights[use], 2)
        rho[1:,:,use.size:] *= 1.4
        z = dks_ku.spin_polarization(rho)
        self.assertLess(z.min(), .1)
        self.assertGreater(z.max(), .7)
        ni = dks_ku.NumInt()
        ni.collinear = 'mcol'
        new = ni.eval_tm('pbe', rho, 2, 'GGA', weight)
        ref = ni.mcfun_eval_xc_adapter('pbe')('pbe', rho, deriv=2, xctype='GGA')
        scale = abs(weight) * rho[0,0]
        for a, b, tol in zip(new, ref, (1e-14, 1e-13, 1e-11)):
            self.assertLess((abs(a - b) * scale).max(), tol)

    def test_kernel_in_occupied_orbitals(self):
        rng = np.random.default_rng(2)
        for xc, collinear, spin_density in CASES:
            mf = magnetised(nh2(), xc, collinear, spin_density)
            obj = dks_ku._Response(mf)
            obj._occ = mf.mo_occ > 0
            co = mf.mo_coeff[:,obj._occ]
            c1 = mf.mo_coeff.dot(rng.standard_normal((2,) + co.shape) +
                                 1j * rng.standard_normal((2,) + co.shape)).transpose(1, 0, 2)
            dm1 = np.array([c.dot(co.conj().T) for c in c1])
            dm1 = dm1 + dm1.conj().transpose(0, 2, 1)
            ref = dks_ku.kernel_matrices(mf, obj._kernel()[1], dm1).dot(co)
            val = np.zeros_like(c1)
            obj._add_kernel(c1, val)
            self.assertGreater(abs(ref).max(), 1e-2)
            self.assertLess(abs(val - ref).max() / abs(ref).max(), 1e-10)

    def test_collinear_functional_is_refused(self):
        mol = nh2()
        mf = dks_ku.scf_object(mol, 'lda,vwn')
        mf._numint.collinear = 'col'
        with self.assertRaisesRegex(ValueError, 'ncol'):
            mf._numint.eval_tm('lda,vwn', np.ones((4, 1, 3)))
        with self.assertRaisesRegex(NotImplementedError, 'LDA only'):
            dks_ku.scf_object(mol, 'pbe', 'ncol')._numint.eval_tm('pbe', np.ones((4, 4, 3)))
        with self.assertRaisesRegex(NotImplementedError, 'meta-GGA'):
            dks_ku.scf_object(mol, 'tpss', 'mcol')
        with self.assertRaisesRegex(TypeError, 'dks_ku.NumInt'):
            from pyscf import dft
            dks_ku._check_method(dft.dks.DKS(mol))

    def test_potential_and_kernel_are_derivatives(self):
        mol = nh2()
        rng = np.random.default_rng(1)
        for xc, collinear, spin_density in CASES:
            mf = magnetised(mol, xc, collinear, spin_density)
            ni, dm0 = mf._numint, mf.make_rdm1()
            c, occ = mf.mo_coeff, mf.mo_occ > 0
            k = rng.standard_normal((c.shape[1], occ.sum())) + 0j
            k += 1j * rng.standard_normal(k.shape)
            k[mf.mo_energy < -1e4] = 0
            x = c.dot(k).dot(c[:,occ].conj().T)
            x = x + x.conj().T
            x *= .02 * abs(dm0).max() / abs(x).max()

            def exc(d):
                return ni.get_vxc(mol, mf.grids, xc, d)[1]

            def vxc(d):
                return ni.get_vxc(mol, mf.grids, xc, d)[2]
            v0 = vxc(dm0)
            self.assertLess(abs(v0 - v0.conj().T).max(), 1e-13)
            fd = (4 * (exc(dm0 + x/2) - exc(dm0 - x/2)) - (exc(dm0 + x) - exc(dm0 - x)) / 2) / 3
            self.assertAlmostEqual(np.einsum('ij,ji', v0, x).real, fd, 8)
            fxc = dks_ku.cache_kernel(mf, dm0)[1]
            km = dks_ku.kernel_matrices(mf, fxc, x)[0]
            h = 1e-2
            fd = (vxc(dm0 + h*x) - vxc(dm0 - h*x)) / (2*h)
            self.assertLess(abs(km - fd).max(), 1e-9, (xc, collinear))


class TestLimits(unittest.TestCase):
    def test_closed_shell_limit(self):
        # no spin density: the Fock derivative and the induced potential
        # are those of the closed-shell code
        mol = gto.M(atom='O 0 0 0; H 0.1 0.9 0.2; H 0.8 -0.3 -0.1', basis='sto-3g', verbose=0)
        for xc, collinear, spin_density in CASES:
            mf = dks_ku.scf_object(mol, xc, collinear, spin_density, grids_level=1)
            mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
            mf.kernel()
            a = dks_nmr.NMR(mf)
            a.spin_density, a.verbose = spin_density, 0
            b = dks_ku._Response(mf)
            b.verbose = 0
            self.assertLess(abs(a.get_fock() - b.get_fock()).max(), 1e-9, xc)
            mo1 = a.solve_mo1()[0]
            va = a.gen_vind(mf, mf.mo_coeff, mf.mo_occ)(mo1)
            vb = b.gen_vind(mf, mf.mo_coeff, mf.mo_occ)(mo1)
            self.assertLess(abs(va - vb).max(), 1e-9, xc)

    def test_exact_exchange_only_is_hartree_fock(self):
        mol = nh2()
        uhf = scf.UHF(mol).run(conv_tol=1e-11)
        a = dhf_ku.reference(mol, (1, 2, 3), uhf)
        b = dks_ku.reference(mol, (1, 2, 3), 'hf', uhf)
        self.assertAlmostEqual(a.e_tot, b.e_tot, 9)
        ra, rb = dhf_ku._Response(a), dks_ku._Response(b)
        ra.verbose = rb.verbose = 0
        self.assertLess(abs(ra.energy_derivative() - rb.energy_derivative()).max(), 1e-8)
        self.assertLess(abs(ra.get_fock() - rb.get_fock(b.make_rdm1())).max(), 1e-6)
        fa, _, _ = ra.torque_free_response()
        fb, _, _ = rb.torque_free_response()
        self.assertLess(abs(fa - fb).max(), 1e-5)


class TestOpenShellDKS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj = cls.run_lda(nh2())

    @staticmethod
    def run_lda(mol):
        obj = dks_ku.PNMR(mol, 'lda,vwn')
        obj.grids_level, obj.verbose = 1, 0
        obj.kernel()
        return obj

    def test_closed_shell_code_refuses(self):
        with self.assertRaisesRegex(NotImplementedError, 'closed shells'):
            nmr.DKS(self.obj.mfs[2]).kernel()

    def test_references(self):
        e = [mf.e_tot for mf in self.obj.mfs]
        self.assertLess(max(e) - min(e), 1e-6)
        self.assertLess(abs(self.obj.directions - np.eye(3)).max(), 1e-2)
        for info in self.obj.info:
            self.assertLess(info['scf_gradient_rest'], 1e-7)
            self.assertLess(abs(np.array(info['soft_mode_energies'])).max(), 1e-5)
            self.assertLess(info['relative_residual'], 1e-8)

    def test_values(self):
        obj = self.obj
        self.assertAlmostEqual(obj.mfs[0].e_tot, -54.64247314, 6)
        self.assertLess(abs(obj.g - np.diag(np.diag(obj.g))).max(), 1e-6)
        shift = (np.diag(obj.g) - 2) * 1e6
        self.assertTrue(np.allclose(shift, [-165.25, 7070.32, 918.09], atol=.1), shift)
        self.assertAlmostEqual(np.trace(obj.hfc[0]) / 3, 21.0134, 2)
        self.assertAlmostEqual(np.trace(obj.hfc[1]) / 3, -60.5215, 2)
        self.assertAlmostEqual(np.trace(obj.sigma_orb[0]) / 3, -234.134, 1)
        self.assertAlmostEqual(np.trace(obj.sigma_orb[1]) / 3, 8.0563, 2)

    def test_translation(self):
        shifted = self.run_lda(nh2((2.0, -1.5, 1.0)))
        self.assertLess(abs(shifted.g - self.obj.g).max(), 1e-9)
        self.assertLess(abs(shifted.hfc - self.obj.hfc).max(), 1e-5)
        self.assertLess(abs(shifted.sigma_orb - self.obj.sigma_orb).max(), 1e-4)

    def test_tilted_direction(self):
        r = self.obj.tilted_direction_check()
        self.assertAlmostEqual(r['spin_length'], 1, 5)
        self.assertLess(r['g'], 1e-5)
        self.assertLess(r['hfc'].max(), 1e-2)
        self.assertLess(r['sigma_orb_relative'].max(), 2e-3)


class TestHigherSpinDKS(unittest.TestCase):
    def test_triplet(self):
        # CH2, S = 1: g and the hyperfine tensors per unit of S do not
        # depend on where the molecule is
        mol = gto.M(atom='C 0 0 0; H 0 0.98 0.42; H 0 -0.98 0.42', basis='sto-3g',
                    spin=2, verbose=0)
        res = []
        for shift in (0., 3.):
            m = mol.copy()
            m.set_geom_(mol.atom_coords() + shift * np.array([1., -1., 2.]), unit='Bohr')
            obj = dks_ku.PNMR(m, 'lda,vwn')
            obj.verbose = 0
            obj.grids_level = 1
            obj.zero_field()
            res.append(obj)
        a, b = res
        self.assertLess(abs(a.g - 2 * np.eye(3)).max(), 1e-3)
        self.assertGreater(abs(a.g - 2 * np.eye(3)).max(), 2e-5)
        self.assertLess(abs(a.g - b.g).max(), 1e-8)
        self.assertLess(abs(a.hfc - b.hfc).max(), 1e-4)
        self.assertEqual(len(a.zero_field_splitting()), 3)


if __name__ == '__main__':
    print('Tests for open-shell DKS')
    unittest.main()
