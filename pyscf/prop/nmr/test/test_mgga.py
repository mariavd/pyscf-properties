#!/usr/bin/env python
'''Meta-GGA functionals in the non-relativistic shieldings (nmr.RKS, nmr.UKS):
the kinetic energy density with London orbitals and the attribute tau_gauge.'''

import unittest
import numpy as np
from pyscf import gto, dft, lib, scf
from pyscf.data import nist
from pyscf.prop import nmr
from pyscf.prop.nmr import rks as rks_nmr

WATER = np.array([[0., 0., .2], [0., 1.43, -.9], [.3, -1.43, -.9]])
AMIDOGEN = np.array([[0., 0., .15], [0., 1.52, -.95], [.2, -1.52, -.95]])
SHIFT = np.array([3., -4., 5.])


def rotation():
    ax = np.array([.3, -.5, .8])
    ax /= np.linalg.norm(ax)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(1.1)*k + (1-np.cos(1.1))*k@k


def molecule(xyz, atoms='OHH', spin=0, basis='sto-3g'):
    return gto.M(atom=list(zip(atoms, xyz)), unit='B', basis=basis, spin=spin,
                 verbose=0)


def shielding(mol, xc='tpss', tau_gauge='dobson', cls=None, gauge_orig=None,
              level=2, **kwargs):
    if cls is None:
        cls = dft.UKS if mol.spin else dft.RKS
    mf = cls(mol)
    mf.xc = xc
    mf.grids.level = level
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    obj = mf.NMR()
    obj.tau_gauge = tau_gauge
    obj.gauge_orig = gauge_orig
    obj.conv_tol = 1e-11
    obj.max_cycle_cphf = 80
    obj.__dict__.update(kwargs)
    return obj.kernel()


class TestMetaGGA(unittest.TestCase):
    def test_translation_and_rotation_rks(self):
        rot = rotation()
        for xc in ('tpss', 'm06l', 'tpssh'):
            for tau_gauge in ('dobson', 'ms'):
                ref = shielding(molecule(WATER), xc, tau_gauge)
                moved = shielding(molecule(WATER + SHIFT), xc, tau_gauge)
                with self.subTest(xc=xc, tau_gauge=tau_gauge):
                    np.testing.assert_allclose(moved, ref, atol=2e-4)
        # a rotated molecule has a rotated integration grid: looser
        for tau_gauge in ('dobson', 'ms'):
            ref = shielding(molecule(WATER), 'tpss', tau_gauge, level=3)
            moved = shielding(molecule((WATER + SHIFT) @ rot.T), 'tpss', tau_gauge, level=3)
            with self.subTest(rotated=tau_gauge):
                np.testing.assert_allclose(
                    np.einsum('ai,nab,bj->nij', rot, moved, rot), ref, atol=3e-3)

    def test_field_free_tau_depends_on_origin(self):
        ref = shielding(molecule(WATER), tau_gauge='none')
        moved = shielding(molecule(WATER + SHIFT), tau_gauge='none')
        self.assertGreater(abs(moved - ref).max(), .1)

    def test_translation_uks(self):
        for xc in ('tpss', 'tpssh'):
            for tau_gauge in ('dobson', 'ms'):
                ref = shielding(molecule(AMIDOGEN, 'NHH', 1), xc, tau_gauge)
                moved = shielding(molecule(AMIDOGEN + SHIFT, 'NHH', 1), xc, tau_gauge)
                with self.subTest(xc=xc, tau_gauge=tau_gauge):
                    np.testing.assert_allclose(moved, ref, atol=2e-4)

    def test_uks_of_closed_shell(self):
        mol = molecule(WATER)
        for tau_gauge in ('dobson', 'ms', 'none'):
            for gauge_orig in (None, (.1, .2, .3)):
                r = shielding(mol, 'tpss', tau_gauge, dft.RKS, gauge_orig)
                u = shielding(mol, 'tpss', tau_gauge, dft.UKS, gauge_orig)
                with self.subTest(tau_gauge=tau_gauge, gauge_orig=gauge_orig):
                    np.testing.assert_allclose(u, r, atol=1e-5)

    def test_forms_differ_and_dobson_is_coupled(self):
        mol = molecule(WATER)
        dobson = shielding(mol, 'tpss', 'dobson')
        ms = shielding(mol, 'tpss', 'ms')
        self.assertGreater(abs(dobson - ms).max(), .1)
        # without the response of the current density the pure functional
        # is neither Dobson's form nor invariant
        uncoupled = shielding(mol, 'tpss', 'dobson', cphf=False)
        self.assertGreater(abs(dobson - uncoupled).max(), .1)
        # common origin: 'dobson' has no explicit term and differs from
        # 'none' through the response of the current density only
        cg = (.1, .2, .3)
        none = shielding(mol, 'tpss', 'none', gauge_orig=cg)
        self.assertGreater(abs(shielding(mol, 'tpss', 'dobson', gauge_orig=cg) - none).max(), .1)
        self.assertGreater(abs(shielding(mol, 'tpss', 'ms', gauge_orig=cg) - none).max(), .1)

    def test_current_kernel_is_antisymmetric_and_linear(self):
        mol = molecule(WATER)
        mf = dft.RKS(mol)
        mf.xc = 'tpss'
        mf.grids.level = 1
        mf.run()
        rng = np.random.default_rng(1)
        a = rng.normal(size=(2, mol.nao, mol.nao))
        a = a - a.transpose(0, 2, 1)
        v = rks_nmr.current_response(mf._numint, mol, mf.grids, mf.xc,
                                     mf.make_rdm1(), a)
        np.testing.assert_allclose(v, -v.transpose(0, 2, 1), atol=1e-12)
        v2 = rks_nmr.current_response(mf._numint, mol, mf.grids, mf.xc,
                                      mf.make_rdm1(), a[0] - 2*a[1])
        np.testing.assert_allclose(v2[0], v[0] - 2*v[1], atol=1e-12)
        # the kernel is symmetric: Tr[a0 v(a1)] = Tr[a1 v(a0)]
        self.assertAlmostEqual(np.einsum('ij,ij', a[0], v[1]),
                               np.einsum('ij,ij', a[1], v[0]), 10)

    def test_guards(self):
        mol = molecule(WATER)
        mf = dft.RKS(mol)
        mf.xc = 'tpss'
        mf.grids.level = 1
        mf.run()
        obj = mf.NMR()
        self.assertEqual(obj.tau_gauge, 'dobson')
        obj.tau_gauge = 'bates'
        self.assertRaises(ValueError, obj.kernel)

    def test_four_component_limit(self):
        # c -> infinity of the four-component Kohn-Sham shieldings with
        # restricted magnetic balance and London orbitals (nmr.DKS)
        mol = molecule(np.array([[0., 0., 0.], [1.43, 1.11, 0.], [-1.43, 1.11, 0.]])
                       + np.array([.3, -.2, .5]))
        for tau_gauge in ('dobson', 'ms', 'none'):
            nr = shielding(mol, 'tpss', tau_gauge)
            rel = []
            for k in (2, 4):
                with lib.temporary_env(scf.hf, overlap_zero_eigenvalue_threshold=1e-12), \
                     lib.temporary_env(lib.param, LIGHT_SPEED=k/nist.ALPHA):
                    mf = dft.dks.UDKS(mol)
                    mf.xc = 'tpss'
                    mf.grids.level = 2
                    mf.max_cycle = 200
                    mf.run(conv_tol=1e-11, conv_tol_grad=1e-6)
                    obj = nmr.DKS(mf)
                    obj.tau_gauge = tau_gauge
                    obj.conv_tol = 1e-10
                    rel.append(obj.kernel())
            with self.subTest(tau_gauge=tau_gauge):
                np.testing.assert_allclose((4*rel[1] - rel[0])/3, nr, atol=2e-3)


if __name__ == '__main__':
    print('Tests for meta-GGA NMR shieldings')
    unittest.main()
