"""Four-component Dirac-Kohn-Sham shieldings for closed shells.

TestDKSResponse: restricted kinetic balance and a common gauge origin.
The basis does not depend on the field, so only the exchange-correlation
kernel is new relative to DHF.

TestDKSFieldDependentBasis: London orbitals and restricted magnetic
balance, which add exchange-correlation terms to the first-order Fock
matrix.

TestDKSReferencePrograms (slow, PYSCF_SLOW_TESTS=1): tensors of DIRAC and
ReSpect for water.
"""
import os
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

    def test_kernel_in_occupied_orbitals(self):
        # OrbitalKernel gives V[D1] C0 of kernel_response and
        # current_response, for arbitrary first-order orbitals and also when
        # nothing is kept between calls.
        from pyscf.prop.nmr.dks_orbital import OrbitalKernel
        mf = self.lda
        mol, ni = mf.mol, mf._numint
        orbo = mf.mo_coeff[:,mf.mo_occ > 0]
        rng = np.random.default_rng(4)
        shape = (2, mf.mo_coeff.shape[1], orbo.shape[1])
        x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        c1 = mf.mo_coeff @ x
        dm1 = c1 @ orbo.conj().T
        dm1 = dm1 + dm1.conj().transpose(0, 2, 1)
        for xc in ('lda,vwn', 'pbe', 'tpss'):
            vxc, kern = dks.closed_shell_kernel(ni, mol, mf.grids, xc,
                                                mf.make_rdm1(), with_vxc=True)
            kcur = None
            if xc == 'tpss':
                kcur = dks.current_kernel(ni, mol, mf.grids, xc, mf.make_rdm1(), vxc)
            for spin_density in dks.SPIN_DENSITIES:
                with self.subTest(xc=xc, spin_density=spin_density):
                    ref = dks.kernel_response(ni, mol, mf.grids, xc, kern, dm1,
                                              spin_density)
                    if kcur is not None:
                        ref += dks.current_response(ni, mol, mf.grids, kcur, dm1)
                    ref = mf.mo_coeff.conj().T @ (ref @ orbo)
                    for mem, blksize in ((2000, None), (0, 560), (3, 1120)):
                        op = OrbitalKernel(mol, mf.grids, kern, orbo,
                                           dks._spin_sign(spin_density), kcur,
                                           mem, blksize)
                        for _ in range(2):
                            v = mf.mo_coeff.conj().T @ op(c1)
                            self.assertLess(abs(v - ref).max(), 1e-11 * abs(ref).max())
                        self.assertLessEqual(op._cached, mem)

    def test_guards(self):
        mol = self.lda.mol
        with self.assertRaisesRegex(NotImplementedError, 'DKS'):
            nmr.DHF(self.lda).kernel()
        with self.assertRaisesRegex(TypeError, 'Dirac-Kohn-Sham'):
            nmr.DKS(scf.dhf.DHF(mol)).kernel()
        self.assertEqual(nmr.DKS(self.lda).mb, 'RMB')
        mf = dft.dks.UDKS(mol)
        mf.xc = 'wb97x_v'
        with lib.temporary_env(mf, converged=True):
            with self.assertRaisesRegex(NotImplementedError, 'nonlocal'):
                rkb(mf).kernel()
        with self.assertRaisesRegex(ValueError, 'tau_gauge'):
            rkb(self.lda, tau_gauge='gi').kernel()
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

    def _finite_field(self, mf, collinear, **kwargs):
        mol = mf.mol
        obj = rkb(mf, shielding_nuc=[0], **kwargs)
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
        uncoupled = rkb(mf, shielding_nuc=[0], cphf=False, **kwargs).kernel()[0]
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

    @unittest.skipIf(mcfun is None, 'mcfun library not found')
    def test_finite_field_range_separated(self):
        self._finite_field(converge(dft.dks.UDKS(water()), 'camb3lyp'), 'mcol')

    @unittest.skipUnless(mcfun and os.environ.get('PYSCF_SLOW_TESTS'),
                         'slow (15 minutes); needs mcfun and PYSCF_SLOW_TESTS=1')
    def test_finite_field_meta_gga(self):
        # PySCF's ground state uses the field-free tau, which is the
        # response with tau_gauge='none'. Tests the kernel of tau.
        mf = converge(dft.dks.UDKS(water()), 'tpss')
        self._finite_field(mf, 'mcol', tau_gauge='none')

    def test_current_dependent_tau_has_no_vector_potential(self):
        # tau(pi) - |j(pi)|^2/2n does not depend on the vector potential at
        # fixed orbitals: with a field-independent basis the explicit terms
        # of the two parts cancel. tau(pi) alone keeps v_tau A.j. What is
        # left is the kernel acting on the tau of the spin density, which
        # changes by A.j_s with the spin current j_s of the ground state
        # (from spin-orbit coupling; 2e-6 here).
        mf = converge(dft.dks.UDKS(water()), 'tpss')
        mol, ni, grids = mf.mol, mf._numint, mf.grids
        dm0 = mf.make_rdm1()
        vxc, kern = dks.closed_shell_kernel(ni, mol, grids, mf.xc, dm0, with_vxc=True)
        self.assertEqual(kern.shape, (5, 5, grids.weights.size))
        kcur = dks.current_kernel(ni, mol, grids, mf.xc, dm0, vxc)
        args = (ni, mol, grids, 'MGGA', vxc, kern, dm0, 'RKB', (.1, -.2, .3))
        ms = dks.explicit_xc_matrices(*args, tau_gauge='ms')
        dobson = dks.explicit_xc_matrices(*args, tau_gauge='dobson', kcur=kcur)
        none = dks.explicit_xc_matrices(*args, tau_gauge='none')
        self.assertGreater(abs(ms).max(), 1e-3)
        self.assertLess(abs(dobson).max(), 1e-3 * abs(ms).max())
        args = args[:5] + (0*kern,) + args[6:]
        dobson = dks.explicit_xc_matrices(*args, tau_gauge='dobson', kcur=kcur)
        self.assertLess(abs(dobson).max(), 1e-10)
        self.assertEqual(abs(none).max(), 0)
        with self.assertRaisesRegex(ValueError, 'current'):
            dks.explicit_xc_matrices(*args, tau_gauge='dobson')

    def test_range_separation_limit(self):
        # omega -> 0: the long-range operator erf(omega r12)/r12 vanishes
        # (up to a constant) and only the short-range fraction is left.
        part = ' + .5*slater, vwn'
        ref = rkb(converge(dft.dks.UDKS(water()), '.2*HF' + part)).kernel()
        for xc, same in (('.2*SR_HF(0.001) + .5*LR_HF(0.001)', True),
                         ('.2*SR_HF(0.4) + .5*LR_HF(0.4)', False)):
            mf = converge(dft.dks.UDKS(water()), xc + part)
            self.assertIsNotNone(dks._xc_type(mf)[2])
            sigma = rkb(mf).kernel()
            if same:
                np.testing.assert_allclose(sigma, ref, atol=1e-5, rtol=0)
            else:
                self.assertGreater(abs(sigma - ref).max(), 1.)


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
        for xc in ('lda,vwn', 'pbe,pbe', 'pbe0', 'camb3lyp'):
            moved = WATER @ q.T + np.array([2.1, -.4, .9])
            mf0 = self.lda if xc == 'lda,vwn' else \
                converge(dft.dks.UDKS(water(WATER + self.shift)), xc, 3)
            mf1 = converge(dft.dks.UDKS(water(moved)), xc, 3)
            for mb in ('RKB', 'RMB'):
                with self.subTest(xc=xc, mb=mb):
                    sigma = nmr.DKS(mf0).run(mb=mb, conv_tol=1e-10).kernel()
                    rot = nmr.DKS(mf1).run(mb=mb, conv_tol=1e-10).kernel()
                    np.testing.assert_allclose(rot, q @ sigma @ q.T, atol=1e-3, rtol=0)

    def test_translation_and_rotation_meta_gga(self):
        # Both gauge-invariant forms of tau pass; the field-free tau fails.
        q = rotation()
        moved = WATER @ q.T + np.array([2.1, -.4, .9])
        mf0 = converge(dft.dks.UDKS(water(WATER + self.shift)), 'tpss', 3)
        mf1 = converge(dft.dks.UDKS(water(moved)), 'tpss', 3)
        iso = {}
        for mb, tau_gauge in (('RMB', 'dobson'), ('RMB', 'ms'), ('RKB', 'none')):
            with self.subTest(mb=mb, tau_gauge=tau_gauge):
                sigma, rot = (nmr.DKS(mf).run(mb=mb, tau_gauge=tau_gauge,
                                              conv_tol=1e-10).kernel() for mf in (mf0, mf1))
                iso[mb, tau_gauge] = sigma[0].trace() / 3
                diff = abs(rot - q @ sigma @ q.T).max()
                if tau_gauge == 'none':
                    self.assertGreater(diff, .1)
                else:
                    self.assertLess(diff, 1e-3)
        self.assertGreater(abs(iso['RMB', 'ms'] - iso['RMB', 'dobson']), 1.)

    def test_nonrelativistic_limit(self):
        # c -> infinity: London-orbital Kohn-Sham shieldings of nmr.RKS.
        # See the DHF test for the overlap threshold.
        def molecule():
            return gto.M(atom='H 0 0 .917; F 0 0 0', basis='sto-3g', verbose=0)
        for xc in ('lda,vwn', 'pbe,pbe', 'camb3lyp'):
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


REFERENCE_WATER = """O 0.6000000000 -0.5000000000 0.7000000000
H 1.4941807342 -0.6689189525 0.4031177976
H 0.4431218323 -1.1590357676 1.3762343806"""


def tensors(text):
    return np.array([float(x) for x in text.replace(';', ' ').split()]).reshape(3, 3, 3)


@unittest.skipUnless(os.environ.get('PYSCF_SLOW_TESTS'), 'slow; set PYSCF_SLOW_TESTS=1')
class TestDKSReferencePrograms(unittest.TestCase):
    """Shielding tensors of other programs for water (angstrom, not in a
    symmetric orientation), uncontracted cc-pVDZ, point nuclei,
    Dirac-Coulomb with all (SS|SS) integrals; computed 22 December 2026.
    Index order of PySCF (field, nuclear moment): both programs print the
    transpose. Atoms O, H, H; ppm.

    With the grids of the comparison (250 radial and 974 angular points in
    PySCF) the programs agree within 3e-4 ppm. The tests use grid level 3,
    which changes the PBE tensors by up to 3e-4 ppm; the tolerance is
    1e-3 ppm.
    """
    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom=REFERENCE_WATER, basis='unc-cc-pvdz', verbose=0)
        cls.mfs = {}

    def reference(self, xc):
        # all 160 spinors: the smallest overlap eigenvalue is 9.4e-7
        if xc not in self.mfs:
            with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12):
                self.mfs[xc] = converge(dft.dks.UDKS(self.mol), xc, 3)
        mf = self.mfs[xc]
        self.assertEqual(mf.mo_coeff.shape[1], 2*self.mol.nao_2c())
        return mf

    def shielding(self, xc, mb, gauge_orig, spin_density, cphf=True):
        obj = nmr.DKS(self.reference(xc))
        obj.mb, obj.gauge_orig, obj.spin_density = mb, gauge_orig, spin_density
        obj.cphf, obj.conv_tol = cphf, 1e-10
        return obj.kernel()

    def test_dirac_lda_common_origin(self):
        # DIRAC 24.0, .DFT LDA, RKB, gauge origin (0, 0, 0), .BETASIGMA;
        # E = -75.922514874660749 hartree; c = 137.03599967994 in both
        dirac = tensors("""
            87.25078945 -24.39918098 52.13332819; -4.07614097 139.83283065 4.34217637;
            32.30543675 16.15145110 113.93621225
            30.80768934 -3.07141209 -3.29291024; -2.71597539 15.67719748 -1.49324974;
            -6.63737534 -1.12856593 15.73699406
            15.14230782 0.76097405 -3.96143989; 0.32523774 21.00300943 -11.60827378;
            -2.55162017 -9.75913129 23.17169669""")
        # the same with .NOSDFT: no kernel
        nosdft = tensors("""
            87.06071951 -24.44421800 52.16110332; -4.11650672 139.65868339 4.31380907;
            32.32529768 16.12956517 113.72463335
            30.80604497 -3.07352760 -3.29345840; -2.71854565 15.66086042 -1.48316770;
            -6.63802944 -1.11955618 15.72055576
            15.11690241 0.76494977 -3.95781189; 0.33132453 20.99708315 -11.61365581;
            -2.54862799 -9.76345920 23.16625434""")
        self.assertAlmostEqual(self.reference('lda,vwn').e_tot, -75.9225148747, 6)
        sigma = self.shielding('lda,vwn', 'RKB', (0., 0., 0.), 'betasigma')
        np.testing.assert_allclose(sigma, dirac, atol=1e-3, rtol=0)
        # without exact exchange and with a field-independent basis the
        # uncoupled result has no kernel
        sigma0 = self.shielding('lda,vwn', 'RKB', (0., 0., 0.), 'betasigma', cphf=False)
        np.testing.assert_allclose(sigma0, nosdft, atol=1e-3, rtol=0)
        self.assertGreater(abs(dirac - nosdft).max(), .15)

    def test_dirac_camb3lyp_common_origin(self):
        # DIRAC 24.0, .DFT CAMB3LYP (alpha 0.19, beta 0.46, mu 0.33), RKB,
        # gauge origin (0, 0, 0), .BETASIGMA; E = -76.457362111066 hartree;
        # computed 24 December 2026. DIRAC's CAM-B3LYP with London orbitals
        # is wrong (O 2072 ppm) and cannot serve as a reference.
        dirac = tensors("""
            84.145982 -23.405886 51.631486; -3.081717 136.154904 4.156585;
            31.487216 16.320557 111.417138
            30.986965 -3.125140 -3.194730; -2.656917 15.748782 -1.463874;
            -6.723156 -1.062017 15.776140
            15.127127 0.833651 -4.056275; 0.269928 21.073340 -11.650669;
            -2.472041 -9.820159 23.301191""")
        self.assertAlmostEqual(self.reference('camb3lyp').e_tot, -76.4573621111, 6)
        sigma = self.shielding('camb3lyp', 'RKB', (0., 0., 0.), 'betasigma')
        np.testing.assert_allclose(sigma, dirac, atol=1e-3, rtol=0)

    def test_dirac_m06l_common_origin(self):
        # DIRAC 24.0, M06-L, RKB, gauge origin (0, 0, 0), .BETASIGMA;
        # E = -76.473015002959 hartree; computed 24 December 2026. DIRAC
        # keeps the field-free kinetic energy density (tau_gauge='none'),
        # so this tests the kernel of tau and nothing of the vector
        # potential; 'ms' differs by 7.8 ppm and 'dobson' by 0.03 ppm.
        dirac = tensors("""
            123.581289 -18.214395 33.695989; -3.155743 157.631925 -2.029810;
            18.778248 6.974195 140.096526
            32.514535 -6.050201 -0.177623; -3.149091 13.724183 -1.390559;
            -8.008855 0.510412 12.277664
            10.049745 1.996516 -4.714486; -1.393616 19.750154 -14.061117;
            -0.047719 -12.156940 22.561171""")
        obj = nmr.DKS(self.reference('m06l'))
        obj.mb, obj.gauge_orig, obj.conv_tol = 'RKB', (0., 0., 0.), 1e-10
        obj.tau_gauge = 'none'
        sigma = obj.kernel()
        # 1.4e-4 ppm with 250 radial and 974 angular points; M06-L is
        # sensitive to the grid, and level 3 gives 8e-3 ppm
        np.testing.assert_allclose(sigma, dirac, atol=2e-2, rtol=0)
        obj.tau_gauge = 'ms'
        self.assertGreater(abs(obj.kernel() - dirac).max(), 5.)

    def test_respect_lda_london(self):
        # ReSpect 5.2.0-beta.13, mdks/svwn5, RMB with London orbitals;
        # E = -75.922514872543 hartree. ReSpect uses the spin density Sigma
        # and c = 137.035999074.
        respect = tensors("""
            360.1111930085 -3.8627975950 -8.6343615260; -3.8627973410 351.1603101748 -11.7994200109;
            -8.6343613703 -11.7994196978 351.0352188060
            41.5411506953 -1.2992133748 -7.2612910643; -2.8210388164 25.9871061591 0.3181607770;
            -5.8820490677 -0.4476611954 28.1374989974
            27.4168859004 1.8162642897 -2.9771790952; 3.3380896164 33.3831463651 -9.4843600447;
            -4.3564211221 -8.7185380750 34.8657238648""")
        sigma = self.shielding('lda,vwn', 'RMB', None, 'sigma')
        np.testing.assert_allclose(sigma, respect, atol=1e-3, rtol=0)
        # beta Sigma differs by 0.0076 ppm on O
        other = self.shielding('lda,vwn', 'RMB', None, 'betasigma')
        self.assertGreater(abs(other - respect).max(), 5e-3)

    def test_respect_pbe_london(self):
        # ReSpect 5.2.0-beta.13, mdks/pbe with noncollinearity v2018, RMB
        # with London orbitals; E = -76.399146824777 hartree. ReSpect's
        # default scheme (v2005) differs by up to 0.03 ppm.
        respect = tensors("""
            354.3307059046 -3.9897219226 -9.3249588927; -3.9897237180 344.7005441410 -12.5708574188;
            -9.3249655136 -12.5708567954 344.7004670610
            41.6283660622 -1.0698539168 -7.1769699681; -2.7318134037 26.7348318372 0.2008701415;
            -5.6707228915 -0.6354713028 28.8692272462
            28.2777631142 1.6514799812 -2.9249687265; 3.3134396427 33.7257520652 -9.1771820998;
            -4.4312151390 -8.3408397804 35.2289105835""")
        self.assertAlmostEqual(self.reference('pbe,pbe').e_tot, -76.3991468121, 5)
        sigma = self.shielding('pbe,pbe', 'RMB', None, 'sigma')
        np.testing.assert_allclose(sigma, respect, atol=1e-3, rtol=0)


if __name__ == '__main__':
    unittest.main()
