"""Four-component Dirac-Kohn-Sham shieldings for closed shells.

TestDKSResponse: restricted kinetic balance and a common gauge origin.
The basis does not depend on the field, so only the exchange-correlation
kernel is new relative to DHF.

TestDKSFieldDependentBasis: London orbitals and restricted magnetic
balance, which add exchange-correlation terms to the first-order Fock
matrix.
"""
import unittest

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.data import nist
from pyscf.prop import nmr
from pyscf.prop.nmr import dhf, dks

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

    def test_kernel_matrix_is_time_odd(self):
        # The matrix of a spin potential is sum_k sigma_k M_k with M_k real
        # and symmetric. PySCF's hermi=1 GGA routine adds an imaginary part.
        mol = self.lda.mol
        ni = self.lda._numint
        n4c = 2 * mol.nao_2c()
        dm = np.random.RandomState(3).rand(2, n4c, n4c)
        dm = dm[0] + 1j*dm[1]
        dm = dm + dm.conj().T
        u = np.vstack(mol.sph2spinor_coeff())
        n = mol.nao
        for xc in ('lda,vwn', 'pbe'):
            kern = dks.closed_shell_kernel(ni, mol, self.lda.grids, xc,
                                           self.lda.make_rdm1())
            v = dks.kernel_response(ni, mol, self.lda.grids, xc, kern, dm)[0]
            v = v[:n4c//2,:n4c//2]
            v = (u @ v @ u.conj().T).reshape(2, n, 2, n)
            aa, ab, ba, bb = v[0,:,0], v[0,:,1], v[1,:,0], v[1,:,1]
            scale = abs(v).max()
            self.assertGreater(scale, 1e-3)
            self.assertLess(abs(aa + bb).max(), 1e-12*scale)
            for m in ((ab + ba)/2, 1j*(ab - ba)/2, (aa - bb)/2):
                self.assertLess(abs(m.imag).max(), 1e-12*scale)
                self.assertLess(abs(m - m.T).max(), 1e-12*scale)

    def test_guards(self):
        mol = self.lda.mol
        with self.assertRaisesRegex(NotImplementedError, 'DKS'):
            nmr.DHF(self.lda).kernel()
        with self.assertRaisesRegex(TypeError, 'Dirac-Kohn-Sham'):
            nmr.DKS(scf.dhf.DHF(mol)).kernel()
        self.assertEqual(nmr.DKS(self.lda).mb, 'RMB')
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


SCHEMES = (('RKB', None), ('RMB', None), ('RMB', (.1, -.2, .3)))


class TestDKSFieldDependentBasis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shift = np.array([.3, -.2, .1])
        cls.lda = converge(dft.dks.UDKS(water(WATER + cls.shift)), 'lda,vwn', 3)

    def test_basis_derivative_gradients(self):
        mf = self.lda
        mol, ni = mf.mol, mf._numint
        xyz = np.random.default_rng(0).normal(size=(20, 3))

        def values(x, mb, orig):
            return dks.field_derivative_ao(
                mol, ni.eval_ao(mol, x, deriv=0, with_s=True), x, mb, orig)
        for mb, orig in SCHEMES:
            with self.subTest(mb=mb, orig=orig):
                a1 = dks.field_derivative_ao(
                    mol, ni.eval_ao(mol, xyz, deriv=1, with_s=True), xyz, mb, orig)
                np.testing.assert_allclose(a1[:,:,0], values(xyz, mb, orig), atol=1e-13)
                for p in range(3):
                    d = np.zeros(3)
                    d[p] = 1e-4
                    fd = (values(xyz+d, mb, orig) - values(xyz-d, mb, orig)) / 2e-4
                    np.testing.assert_allclose(a1[:,:,1+p], fd, atol=1e-6)

    def test_block_size(self):
        # The grid blocks follow max_memory (the field derivatives of the
        # basis need several times the memory of the basis itself), and the
        # result does not depend on them.
        mf = self.lda
        mol = mf.mol
        ngrids = mf.grids.weights.size
        n2c = mol.nao_2c()
        blk = dks.r_numint.BLKSIZE
        for ncomp in (1, 4):
            for mem in (1e-3, 1, 50):
                size = dks._explicit_blksize(mf.grids, n2c, ncomp, mem)
                self.assertEqual(size % blk, 0)
                self.assertGreaterEqual(size, blk)
                if size > blk:
                    # 8 times the basis spinors of a block fit
                    self.assertLessEqual(8 * 4 * ncomp * n2c * 16 * size, mem * 1e6)
        self.assertEqual(dks._explicit_blksize(mf.grids, n2c, 4, 1e9),
                         (ngrids + blk - 1) // blk * blk)
        rng = np.random.default_rng(1)
        for xctype, nvar in (('LDA', 1), ('GGA', 4)):
            vxc = rng.normal(size=(nvar, ngrids))
            kern = rng.normal(size=(nvar, nvar, ngrids))
            kern = kern + kern.transpose(1, 0, 2)
            with self.subTest(xctype=xctype):
                one, many = [dks.explicit_xc_matrices(
                    mf._numint, mol, mf.grids, xctype, vxc, kern, mf.make_rdm1(),
                    'RMB', None, max_memory=mem) for mem in (2000, 1)]
                self.assertLess(dks._explicit_blksize(mf.grids, n2c, nvar, 1), ngrids / 10)
                np.testing.assert_allclose(many, one, atol=1e-11 * abs(one).max())

    def test_overlap_limit(self):
        # With v_xc = 1 and no kernel the potential term is the analytic
        # first-order overlap matrix. The charge density created by the
        # basis derivatives vanishes; the spin density does not.
        mf = self.lda
        mol = mf.mol
        ngrids = mf.grids.weights.size
        for xctype, nvar in (('LDA', 1), ('GGA', 4)):
            vxc = np.zeros((nvar, ngrids))
            vxc[0] = 1
            kern = np.zeros((nvar, nvar, ngrids))
            for mb, orig in SCHEMES:
                with self.subTest(xctype=xctype, mb=mb, orig=orig):
                    vmat, den = dks.explicit_xc_matrices(
                        mf._numint, mol, mf.grids, xctype, vxc, kern,
                        mf.make_rdm1(), mb, orig, return_density=True)
                    np.testing.assert_allclose(vmat, dhf.make_s10(mol, orig, mb),
                                               atol=1e-6, rtol=0)
                    self.assertLess(max(abs(n).max() for _, n, m in den), 1e-10)
                    self.assertGreater(max(abs(m).max() for _, n, m in den), 1e-5)

    def test_explicit_terms_finite_difference(self):
        # Build the non-collinear LDA potential matrix from basis functions
        # Phi + B Phi^(b) and the unperturbed density matrix, and
        # differentiate numerically with respect to B.
        mf = self.lda
        mol, ni, grids = mf.mol, mf._numint, mf.grids
        dm0 = mf.make_rdm1()
        n2c = mol.nao_2c()
        c1 = .5 / lib.param.LIGHT_SPEED
        vxc, kern = dks.closed_shell_kernel(ni, mol, grids, mf.xc, dm0,
                                            with_vxc=True)
        args = (None, (0, mol.nbas), mol.ao_loc_2c())

        def potential(mb, orig, b, field, sgn):
            ll = np.zeros((n2c, n2c), complex)
            ss = np.zeros_like(ll)
            for ao, mask, weight, coords \
                    in ni.block_loop(mol, grids, 2*n2c, 0, 2000, with_s=True):
                ao = ao + field * dks.field_derivative_ao(mol, ao, coords, mb, orig)[b]
                rl = dks._pair_rho(ao[:2], ao[:2], dm0[:n2c,:n2c])[:,0].real
                rs = dks._pair_rho(ao[2:], ao[2:], dm0[n2c:,n2c:])[:,0].real * c1**2
                n = rl[0] + rs[0]
                m = rl[1:4] + sgn * rs[1:4]
                s = np.linalg.norm(m, axis=0)
                v = ni.libxc.eval_xc(mf.xc, np.array([(n+s)/2, (n-s)/2]),
                                     spin=1, deriv=1)[1][0]
                w = np.zeros((4, 1, weight.size))
                w[0,0] = (v[:,0] + v[:,1]) / 2 * weight
                ok = s > 1e-30
                w[1:4,0,ok] = ((v[:,0] - v[:,1]) / 2 * weight)[ok] * m[:,ok] / s[ok]
                ll += dks._pair_mat(mol, ao[:2], ao[:2], w, *args)
                w[1:4] *= sgn
                ss += dks._pair_mat(mol, ao[2:], ao[2:], w, *args)
            return ll, ss * c1**2

        h = 1e-4
        for mb, orig in SCHEMES:
            for spin_density, sgn in (('betasigma', -1), ('sigma', 1)):
                ref = dks.explicit_xc_matrices(ni, mol, grids, 'LDA', vxc, kern, dm0,
                                               mb, orig, spin_density)
                nokern = dks.explicit_xc_matrices(ni, mol, grids, 'LDA', vxc, 0*kern,
                                                  dm0, mb, orig, spin_density)
                with self.subTest(mb=mb, orig=orig, spin_density=spin_density):
                    # the kernel term is about 1e-5; the truncation error 2e-10
                    self.assertGreater(abs(ref - nokern).max(), 5e-6)
                    for b in range(3):
                        p = potential(mb, orig, b, h, sgn)
                        m = potential(mb, orig, b, -h, sgn)
                        np.testing.assert_allclose((p[0]-m[0])/(2*h), ref[b,:n2c,:n2c],
                                                   atol=1e-9, rtol=0)
                        np.testing.assert_allclose((p[1]-m[1])/(2*h), ref[b,n2c:,n2c:],
                                                   atol=1e-9, rtol=0)

    def test_exact_exchange_limit(self):
        mol = self.lda.mol
        ref = converge(scf.dhf.DHF(mol)).NMR()
        mf = converge(dft.dks.UDKS(mol), 'hf')
        obj = nmr.DKS(mf)
        ref.conv_tol = obj.conv_tol = 1e-10
        for ref.mb, ref.gauge_orig in SCHEMES[:2]:
            obj.mb, obj.gauge_orig = ref.mb, ref.gauge_orig
            with self.subTest(mb=ref.mb):
                np.testing.assert_allclose(obj.kernel(), ref.kernel(), atol=2e-5, rtol=0)

    def test_translation_and_rotation(self):
        # London orbitals: shieldings do not depend on where the molecule is.
        q = rotation()
        for xc in ('lda,vwn', 'pbe,pbe', 'pbe0'):
            moved = WATER @ q.T + np.array([2.1, -.4, .9])
            mf0 = self.lda if xc == 'lda,vwn' else \
                converge(dft.dks.UDKS(water(WATER + self.shift)), xc, 3)
            mf1 = converge(dft.dks.UDKS(water(moved)), xc, 3)
            for mb in ('RKB', 'RMB'):
                with self.subTest(xc=xc, mb=mb):
                    sigma = nmr.DKS(mf0).run(mb=mb, conv_tol=1e-10).kernel()
                    rot = nmr.DKS(mf1).run(mb=mb, conv_tol=1e-10).kernel()
                    np.testing.assert_allclose(rot, q @ sigma @ q.T, atol=1e-3, rtol=0)

    def test_nonrelativistic_limit(self):
        # c -> infinity: London-orbital Kohn-Sham shieldings of nmr.RKS.
        # See the DHF test for the overlap threshold.
        def molecule():
            return gto.M(atom='H 0 0 .917; F 0 0 0', basis='sto-3g', verbose=0)
        for xc in ('lda,vwn', 'pbe,pbe'):
            ref = converge(dft.RKS(molecule()), xc, 3)
            nr = nmr.RKS(ref).kernel().trace(axis1=1, axis2=2) / 3
            shifts = []
            for k in (1, 2, 4):
                with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12), \
                     lib.temporary_env(lib.param, LIGHT_SPEED=k/nist.ALPHA):
                    mf = converge(dft.dks.UDKS(molecule()), xc, 3)
                    iso = nmr.DKS(mf).kernel().trace(axis1=1, axis2=2) / 3
                    shifts.append((iso - nr) * k**2)
            with self.subTest(xc=xc):
                self.assertGreater(abs(shifts[0][1]), .1)
                for delta in shifts[1:]:
                    np.testing.assert_allclose(delta, shifts[0], rtol=.03, atol=2e-3)


if __name__ == '__main__':
    unittest.main()
