"""Four-component Dirac-Kohn-Sham shieldings, stage 1.

Closed shells, LDA/GGA/global hybrids, restricted kinetic balance and a
common gauge origin: the basis does not depend on the field, so only the
exchange-correlation kernel is new relative to DHF.
"""
import unittest

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.data import nist
from pyscf.prop import nmr
from pyscf.prop.nmr import dks

try:
    import mcfun
except ImportError:
    mcfun = None

WATER = np.array([[0., 0., 0.], [1.43, 1.11, 0.], [-1.43, 1.11, 0.]])


def water(xyz=WATER, basis='sto-3g'):
    return gto.M(atom=list(zip(('O', 'H', 'H'), xyz)), unit='B', basis=basis,
                 verbose=0)


def converge(mf, xc=None, level=1):
    if xc is not None:
        mf.xc = xc
        mf.grids.level = level
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-7)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return mf


def rkb(mf, **kwargs):
    obj = nmr.DKS(mf)
    obj.mb = 'RKB'
    obj.gauge_orig = (.1, -.2, .3)
    obj.conv_tol = 1e-10
    obj.__dict__.update(kwargs)
    return obj


def rotation():
    ax = np.array([.3, -.5, .8])
    ax /= np.linalg.norm(ax)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(1.1)*k + (1-np.cos(1.1))*k@k


class TestDKSResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lda = converge(dft.dks.UDKS(water()), 'lda,vwn')

    def test_kernel_is_triplet_kernel(self):
        # Finite difference of the spin-polarised LDA potential at s = 0.
        mf = self.lda
        ni, mol = mf._numint, mf.mol
        kern = dks.closed_shell_kernel(ni, mol, mf.grids, mf.xc, mf.make_rdm1())
        self.assertEqual(kern.shape, (1, 1, mf.grids.weights.size))
        rho = ni.get_rho(mol, mf.make_rdm1(), mf.grids)
        sel = rho > 1e-4
        d = 1e-5 * rho[sel]
        libxc = ni.libxc

        def vs(s):
            v = libxc.eval_xc(mf.xc, np.array([(rho[sel]+s)/2, (rho[sel]-s)/2]),
                              spin=1, deriv=1)[1][0]
            return (v[:,0] - v[:,1]) / 2
        fd = (vs(d) - vs(-d)) / (2*d)
        np.testing.assert_allclose(kern[0,0,sel], fd, rtol=1e-5)

    @unittest.skipIf(mcfun is None, 'mcfun library not found')
    def test_kernel_against_multicollinear(self):
        # The multicollinear kernel of a closed shell is the collinear
        # triplet kernel on each spin component, with no coupling between
        # the components or to the charge density.
        mol = self.lda.mol
        for mf in (self.lda, converge(dft.dks.UDKS(mol), 'pbe,pbe')):
            dm0 = mf.make_rdm1()
            kern = dks.closed_shell_kernel(mf._numint, mol, mf.grids, mf.xc, dm0)
            ni = mf._numint.copy()
            ni.collinear = 'mcol'
            ref = ni.cache_xc_kernel1(mol, mf.grids, mf.xc, dm0)[2]
            sel = mf._numint.get_rho(mol, dm0, mf.grids) > 1e-6
            scale = abs(kern[...,sel]).max()
            for i in range(1, 4):
                self.assertLess(abs(ref[i,:,i,:] - kern)[...,sel].max(), 1e-9*scale)
                for j in range(4):
                    if i != j:
                        self.assertLess(abs(ref[i,:,j,:][...,sel]).max(), 1e-9*scale)

    def test_guards(self):
        mol = self.lda.mol
        with self.assertRaisesRegex(NotImplementedError, 'DKS'):
            nmr.DHF(self.lda).kernel()
        with self.assertRaisesRegex(TypeError, 'Dirac-Kohn-Sham'):
            nmr.DKS(scf.dhf.DHF(mol)).kernel()
        obj = nmr.DKS(self.lda)
        self.assertEqual(obj.mb, 'RMB')
        for mb, orig, msg in (('RMB', None, 'London'), ('RKB', None, 'London'),
                              ('RMB', (0., 0., 0.), 'magnetic balance')):
            obj.mb, obj.gauge_orig = mb, orig
            with self.subTest(mb=mb, orig=orig):
                with self.assertRaisesRegex(NotImplementedError, msg):
                    obj.kernel()
        for xc, msg in (('tpss', 'meta-GGA'), ('camb3lyp', 'range-separated'),
                        ('wb97x_v', 'range-separated|nonlocal')):
            mf = dft.dks.UDKS(mol)
            mf.xc = xc
            with self.subTest(xc=xc), lib.temporary_env(mf, converged=True):
                with self.assertRaisesRegex(NotImplementedError, msg):
                    rkb(mf).kernel()
        with self.assertRaisesRegex(ValueError, 'spin_density'):
            rkb(self.lda, spin_density='alpha').kernel()

    def test_exact_exchange_limit(self):
        # 100% exact exchange and no functional is Dirac-Hartree-Fock. The
        # DHF driver also includes the Coulomb response, which vanishes.
        mol = self.lda.mol
        ref = converge(scf.dhf.DHF(mol)).NMR()
        ref.mb, ref.gauge_orig, ref.conv_tol = 'RKB', (.1, -.2, .3), 1e-10
        mf = converge(dft.dks.UDKS(mol), 'hf')
        np.testing.assert_allclose(rkb(mf).kernel(), ref.kernel(), atol=2e-5, rtol=0)

    def test_no_charge_response(self):
        mf = self.lda
        obj = rkb(mf)
        obj.kernel()
        co = mf.mo_coeff[:,mf.mo_occ > 0]
        dm1 = mf.mo_coeff @ obj.mo10 @ co.conj().T
        dm1 = dm1 + dm1.conj().transpose(0, 2, 1)
        self.assertGreater(abs(dm1).max(), 1e-2)
        vj = mf.get_j(mf.mol, dm1, hermi=1)
        self.assertLess(abs(vj).max(), 1e-8)

    def test_rotation(self):
        # A kernel acting on the z component of the spin density only
        # (PySCF's collinear default) breaks this by 0.02-0.03 ppm. Grid
        # level 3 keeps the orientation dependence of the grid below 1e-4.
        q = rotation()
        for xc in ('lda,vwn', 'pbe,pbe', 'pbe0'):
            with self.subTest(xc=xc):
                sigma = rkb(converge(dft.dks.UDKS(water()), xc, 3)).kernel()
                mf = converge(dft.dks.UDKS(water(WATER @ q.T)), xc, 3)
                rot = rkb(mf, gauge_orig=q @ np.array([.1, -.2, .3])).kernel()
                self.assertGreater(abs(sigma[1,0,1]), 1.)
                np.testing.assert_allclose(rot, q @ sigma @ q.T, atol=5e-4, rtol=0)

    def test_kernel_matters_and_spin_density_definitions(self):
        obj = rkb(self.lda)
        coupled = obj.kernel()
        uncoupled = rkb(self.lda, cphf=False).kernel()
        self.assertGreater(abs(coupled - uncoupled).max(), 1e-3)
        sigma = rkb(self.lda, spin_density='sigma').kernel()
        diff = abs(sigma - coupled).max()
        self.assertGreater(diff, 1e-8)
        self.assertLess(diff, .1)

    def _finite_field(self, mf, collinear):
        mol = mf.mol
        obj = rkb(mf, shielding_nuc=[0])
        sigma = obj.kernel()[0]
        np.testing.assert_array_equal(obj.dia(), 0.)
        h0 = mf.get_hcore()
        h1 = obj.get_fock()
        with mol.with_rinv_origin(mol.atom_coord(0)):
            ls = .5 * mol.intor('int1e_sa01sp_spinor', 3)
        n = mol.nao_2c()

        def moment(b, field):
            pert = dft.dks.UDKS(mol)
            pert.xc = mf.xc
            pert.grids = mf.grids
            pert.collinear = collinear
            pert.get_hcore = lambda *args: h0 + field * h1[b]
            pert.conv_tol = 1e-13
            pert.conv_tol_grad = 1e-9
            pert.kernel(dm0=mf.make_rdm1())
            self.assertTrue(pert.converged)
            dm = pert.make_rdm1()[n:,:n]
            return np.array([2 * np.trace(x @ dm).real for x in ls])

        # The kernel changes these elements by up to 0.07 (LDA) and 0.10
        # ppm (PBE); finite field and response agree to 2e-4 ppm.
        uncoupled = rkb(mf, shielding_nuc=[0], cphf=False).kernel()[0]
        self.assertGreater(abs(uncoupled - sigma).max(), .05)
        h = 1e-3
        for b in range(3):
            fd = (moment(b, h) - moment(b, -h)) / (2*h) * nist.ALPHA**2 * 1e6
            np.testing.assert_allclose(fd, sigma[b], atol=1e-3, rtol=0)

    def test_finite_field_lda(self):
        # Field-perturbed SCF with PySCF's non-collinear LDA potential.
        self._finite_field(self.lda, 'ncol')

    @unittest.skipIf(mcfun is None, 'mcfun library not found')
    def test_finite_field_pbe(self):
        self._finite_field(converge(dft.dks.UDKS(water()), 'pbe,pbe'), 'mcol')


if __name__ == '__main__':
    unittest.main()
