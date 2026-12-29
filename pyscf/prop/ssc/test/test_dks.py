#!/usr/bin/env python
'''4c Kohn-Sham (DKS) spin-spin couplings of closed shells.'''
import unittest
import numpy as np
from pyscf import gto, scf, dft, lib
from pyscf.data import nist
from pyscf.prop import ssc
from pyscf.prop.ssc import dhf as ssc_dhf, dks as ssc_dks

try:
    import mcfun
except ImportError:
    mcfun = None

WATER = np.array([[0., 0., 0.], [1.43, 1.11, 0.], [-1.43, 1.11, 0.]])
PAIRS = [(1, 0), (0, 1), (2, 1)]


def water(basis='sto-3g'):
    return gto.M(atom=list(zip(('O', 'H', 'H'), WATER)), unit='B', basis=basis,
                 verbose=0)


def converge(mf, xc=None, level=1):
    if xc is not None:
        mf.xc = xc
        mf.grids.level = level
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-7)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return mf


def coupling(mf, mb='RKB', cls=ssc_dks.SSC, **kwargs):
    obj = cls(mf)
    obj.mb = mb
    obj.cphf = True
    obj.conv_tol = 1e-10
    obj.max_cycle_cphf = 200
    obj.nuc_pair = PAIRS
    obj.verbose = 0
    obj.__dict__.update(kwargs)
    return obj


def operators(mol, atom):
    '''c alpha.(e_b x r_K)/r_K^3 in the four-component AO basis'''
    n = mol.nao_2c()
    with mol.with_rinv_origin(mol.atom_coord(atom)):
        a01 = mol.intor('int1e_sa01sp_spinor', 3)
    h = np.zeros((3, 2*n, 2*n), complex)
    h[:,:n,n:] = .5 * a01
    h[:,n:,:n] = .5 * a01.conj().transpose(0, 2, 1)
    return h


class TestDKSCouplings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lda = converge(dft.dks.UDKS(water()), 'lda,vwn')

    def test_guards(self):
        with self.assertRaises(TypeError):
            ssc_dhf.SSC(self.lda)
        with self.assertRaises(TypeError):
            ssc_dks.SSC(scf.dhf.DHF(water()))
        obj = coupling(self.lda, tau_gauge='ms')
        with self.assertRaises(ValueError):
            obj.gen_vind(self.lda, self.lda.mo_coeff, self.lda.mo_occ)
        obj = coupling(self.lda, mb='sternheim')
        with self.assertRaises(NotImplementedError):
            obj.solve_mo1()
        self.assertIs(ssc.DKS, ssc_dks.SSC)

    def test_exact_exchange_limit(self):
        # 100 % exact exchange and no correlation is Hartree-Fock
        ref = converge(scf.dhf.DHF(water()))
        mf = converge(dft.dks.UDKS(water()), 'hf')
        for mb in ('RKB', 'RMB'):
            e_hf = coupling(ref, mb, ssc_dhf.SSC).kernel()
            e_ks = coupling(mf, mb).kernel()
            np.testing.assert_allclose(e_ks, e_hf, atol=1e-6*abs(e_hf).max(), rtol=0)

    def test_residual_and_symmetry(self):
        mf = self.lda
        obj = coupling(mf)
        mo1 = obj.solve_mo1()[0]
        occ = mf.mo_occ > 0
        h1 = np.asarray(ssc_dhf.make_h1(mf.mol, mf.mo_coeff, mf.mo_occ, [0, 1]))
        eai = mf.mo_energy[~occ][:,None] - mf.mo_energy[occ]
        res = eai * mo1 + obj.gen_vind(mf, mf.mo_coeff, mf.mo_occ)(mo1).reshape(mo1.shape) + h1
        rel = (np.linalg.norm(res.reshape(len(h1), -1), axis=1)
               / np.linalg.norm(h1.reshape(len(h1), -1), axis=1))
        self.assertLess(rel.max(), 1e-8)
        # RKB: K(O,H) from the moment of H is the transpose of K(H,O)
        e = obj.kernel(mo1=mo1)
        np.testing.assert_allclose(e[0], e[1].T, atol=1e-8*abs(e).max(), rtol=0)
        # the kernel matters
        e0 = coupling(mf, cphf=False).kernel()
        self.assertGreater(abs(e0 - e).max(), 1e-2*abs(e).max())

    def _finite_moment(self, mf, collinear, spin_density='betasigma'):
        # SCF with the moment of nucleus K in the Hamiltonian; the
        # derivative of <c alpha.A_L> is the RKB coupling
        mol = mf.mol
        e = coupling(mf, spin_density=spin_density).kernel() / nist.ALPHA**4
        h0 = mf.get_hcore()
        ops = {a: operators(mol, a) for a in range(mol.natm)}

        def moments(k, b, x):
            pert = dft.dks.UDKS(mol)
            pert.xc = mf.xc
            pert.grids = mf.grids
            pert.collinear = collinear
            pert.get_hcore = lambda *args: h0 + x * ops[k][b]
            pert.conv_tol = 1e-13
            pert.conv_tol_grad = 1e-9
            pert.kernel(dm0=mf.make_rdm1())
            self.assertTrue(pert.converged)
            dm = pert.make_rdm1()
            return {l: np.einsum('aij,ji->a', ops[l], dm).real for l in range(mol.natm)}

        # the contact field polarizes the core strongly: 1e-3 is already
        # 1 % outside the linear regime, 1e-5 agrees to 2e-5 relative
        x = 1e-5
        for b in range(3):
            for k in (0, 1):
                up, dn = moments(k, b, x), moments(k, b, -x)
                for n, (l, kk) in enumerate(PAIRS):
                    if kk == k:
                        fd = (up[l] - dn[l]) / (2*x)
                        np.testing.assert_allclose(fd, e[n][:,b], atol=5e-5*abs(e).max(), rtol=0)

    def test_finite_moment_lda(self):
        self._finite_moment(self.lda, 'ncol')

    @unittest.skipIf(mcfun is None, 'mcfun library not found')
    def test_finite_moment_pbe(self):
        self._finite_moment(converge(dft.dks.UDKS(water()), 'pbe,pbe'), 'mcol')

    def test_spin_density_definitions(self):
        a = coupling(self.lda).kernel()
        b = coupling(self.lda, spin_density='sigma').kernel()
        diff = abs(a - b).max() / abs(a).max()
        self.assertGreater(diff, 1e-9)
        self.assertLess(diff, 1e-3)

    def test_nonrelativistic_limit(self):
        # c -> infinity: DSO + PSO + FC + SD of the non-relativistic
        # Kohn-Sham couplings (g_e = 2), approached as 1/c^2
        def molecule():
            return gto.M(atom='H 0 0 .917; F 0 0 0', basis='sto-3g', verbose=0)
        pairs = [(0, 1)]
        for xc in ('lda,vwn', 'pbe,pbe', 'pbe0'):
            ref = converge(dft.RKS(molecule()), xc, 3)
            obj = ssc.RKS(ref)
            obj.verbose = 0
            obj.nuc_pair = pairs
            obj.cphf = True
            obj.conv_tol = 1e-11
            obj.with_fcsd = True
            nr = np.trace(obj.kernel()[0]) / 3 / nist.ALPHA**4
            shifts = []
            for k in (2, 4, 8):
                with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12), \
                     lib.temporary_env(lib.param, LIGHT_SPEED=k/nist.ALPHA):
                    mf = converge(dft.dks.UDKS(molecule()), xc, 3)
                    e = coupling(mf, 'RMB', nuc_pair=pairs).kernel()[0]
                    shifts.append((np.trace(e) / 3 / nist.ALPHA**4 - nr) * k**2)
            with self.subTest(xc=xc):
                self.assertGreater(abs(shifts[0]), 1e-3*abs(nr))
                for delta in shifts[1:]:
                    np.testing.assert_allclose(delta, shifts[0], rtol=.1, atol=2e-3*abs(nr))

    def test_meta_gga(self):
        # (a) field-free tau: the non-relativistic limit is the meta-GGA
        #     coupling of pyscf.prop.ssc (no current term there);
        # (b) the tau of the spin density with the vector potential of the
        #     nucleus, tau_expl = A_K . j_i: falls as 1/c^2, its matrix is
        #     the one that the density-side evaluation of the kernel gives,
        #     and the coupling tensor stays symmetric between the nuclei.
        from pyscf.dft import r_numint
        from pyscf.prop.nmr import dks as nmr_dks

        def molecule():
            return gto.M(atom='H 0 0 .917; F 0 0 0', basis='sto-3g', verbose=0)
        pairs = [(0, 1), (1, 0)]
        xc = 'tpss'
        ref = converge(dft.RKS(molecule()), xc, 3)
        obj = ssc.RKS(ref)
        obj.verbose = 0
        obj.nuc_pair = pairs[:1]
        obj.cphf = True
        obj.conv_tol = 1e-11
        obj.with_fcsd = True
        nr = np.trace(obj.kernel()[0]) / 3 / nist.ALPHA**4
        shifts, size = [], []
        for k in (4, 8):
            with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12), \
                 lib.temporary_env(lib.param, LIGHT_SPEED=k/nist.ALPHA):
                mf = converge(dft.dks.UDKS(molecule()), xc, 3)
                e = coupling(mf, 'RMB', nuc_pair=pairs[:1], tau_gauge='none').kernel()[0]
                shifts.append((np.trace(e) / 3 / nist.ALPHA**4 - nr) * k**2)
                obj = coupling(mf, 'RKB', nuc_pair=pairs)
                tau = obj.spin_tau([0, 1])
                w = mf.grids.weights
                size.append(np.einsum('big,g->', abs(tau[1][0]), w) * k**2)
                if k != 4:
                    continue
                self.assertTrue(obj._with_spin_tau())
                e_with = obj.kernel()
                mo1 = obj.mo10.reshape(2, 3, -1, obj.mo10.shape[-1])
                off = coupling(mf, 'RKB', nuc_pair=pairs, nuclear_spin_tau=False)
                e_without = off.kernel()
                none = coupling(mf, 'RKB', nuc_pair=pairs, tau_gauge='none')
                self.assertFalse(none._with_spin_tau())
                # the term is there, is small, and keeps K_LK = K_KL^T
                diff = abs(e_with - e_without).max()
                self.assertGreater(diff, 1e-6 * abs(e_with).max())
                self.assertLess(diff, 1e-2 * abs(e_with).max())
                np.testing.assert_allclose(e_with[0], e_with[1].T, rtol=0,
                                           atol=1e-8*abs(e_with).max())
                # Tr[D1 V_expl] from the matrix against the integral of the
                # spin variables of D1 with the kernel and tau_expl
                occ = mf.mo_occ > 0
                c = mf.mo_coeff
                d1 = c[:,~occ] @ mo1[0,2] @ c[:,occ].conj().T
                d1 = d1 + d1.conj().T
                vmat = tau[1][1][2]      # same component: others vanish by symmetry
                lhs = np.einsum('pq,qp->', vmat, d1).real
                ni = mf._numint
                kern = nmr_dks.closed_shell_kernel(ni, mf.mol, mf.grids, xc, mf.make_rdm1())
                n2c = mf.mol.nao_2c()
                c1 = .5 / lib.param.LIGHT_SPEED
                rhs, p1 = 0, 0
                for ao, mask, weight, coords in ni.block_loop(mf.mol, mf.grids, 2*n2c, 1, 2000, with_s=True):
                    p0, p1 = p1, p1 + weight.size
                    rl = r_numint._eval_rho_2c(mf.mol, ao[:2], np.array(d1[:n2c,:n2c], order='C'), mask, 'MGGA', 1)
                    rs = r_numint._eval_rho_2c(mf.mol, ao[2:], np.array(d1[n2c:,n2c:], order='C'), mask, 'MGGA', 1)
                    m = rl[1:4] - c1**2 * rs[1:4]
                    rhs += np.einsum('ixg,xg,ig,g->', m, kern[:,4,p0:p1], tau[1][0][2][:,p0:p1], weight)
                self.assertGreater(abs(rhs), 1e-5)
                self.assertAlmostEqual(lhs / rhs, 1, 8)
        self.assertGreater(abs(shifts[0]), 1e-3*abs(nr))
        np.testing.assert_allclose(shifts[1], shifts[0], rtol=.1, atol=2e-3*abs(nr))
        np.testing.assert_allclose(size[1], size[0], rtol=2e-2)


if __name__ == '__main__':
    print('Tests for 4c Kohn-Sham spin-spin couplings')
    unittest.main()
