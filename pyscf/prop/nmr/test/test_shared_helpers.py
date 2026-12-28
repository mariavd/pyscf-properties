'''The NMR get_fock and solve_mo1 are shared with other properties, and the
field-free response needs a field-free reference.'''
import unittest
import numpy
from pyscf import gto, scf, dft
from pyscf.prop import nmr
from pyscf.prop.nsr import rhf as nsr_rhf, rks as nsr_rks, uks as nsr_uks
from pyscf.prop.rotational_gtensor import rhf as rotg_rhf, rks as rotg_rks, uks as rotg_uks
from pyscf.prop.magnetizability import rhf as mag_rhf, rks as mag_rks, uks as mag_uks
from pyscf.prop.nmr import rhf as rhf_nmr
from pyscf.prop.gtensor import uks as uks_g
from pyscf.prop.esr import uks as uks_esr


def setUpModule():
    global mol, radical
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                basis='sto-3g', verbose=0)
    radical = gto.M(atom='N 0 0 0; H 0 0.80 0.60; H 0 -0.80 0.60',
                    basis='sto-3g', spin=1, verbose=0)


def tearDownModule():
    global mol, radical
    del mol, radical


def _consumers(m):
    if m.spin:
        return nsr_uks.NSR, rotg_uks.RotationalGTensor, mag_uks.Magnetizability
    return nsr_rks.NSR, rotg_rks.RotationalGTensor, mag_rks.Magnetizability


def _ks(m, xc):
    mf = m.KS(xc=xc)
    mf.grids.level = 1
    return mf.run(conv_tol=1e-11)


class KnownValues(unittest.TestCase):
    def test_consumers_without_tau_gauge(self):
        # GGA, global hybrid and long-range-corrected functionals, London
        # orbitals and common origin, for the classes that reuse get_fock and
        # solve_mo1 and have no attribute tau_gauge
        for m in (mol, radical):
            for xc in ('bp86', 'b3lyp', 'wb97x'):
                mf = _ks(m, xc)
                for cls in _consumers(m):
                    for orig in (None, (0.1, 0.2, 0.3)):
                        with self.subTest(spin=m.spin, xc=xc, cls=cls.__name__,
                                          gauge_orig=orig):
                            obj = cls(mf)
                            self.assertFalse(hasattr(obj, 'tau_gauge'))
                            obj.gauge_orig = orig
                            self.assertTrue(numpy.isfinite(obj.kernel()).all())

    def test_gtensor_esr_uks(self):
        for xc in ('bp86', 'b3lyp'):
            mf = _ks(radical, xc)
            for cls in (uks_g.GTensor, uks_esr.ESR):
                with self.subTest(xc=xc, cls=cls.__name__):
                    obj = cls(mf)
                    self.assertFalse(hasattr(obj, 'tau_gauge'))
                    self.assertTrue(numpy.isfinite(obj.kernel()).all())

    def test_meta_gga_refused_without_implementation(self):
        for m in (mol, radical):
            mf = _ks(m, 'tpss')
            for cls in _consumers(m):
                for orig in (None, (0.1, 0.2, 0.3)):
                    with self.subTest(spin=m.spin, cls=cls.__name__, gauge_orig=orig):
                        obj = cls(mf)
                        obj.gauge_orig = orig
                        self.assertRaises(NotImplementedError, obj.kernel)
        mf = _ks(radical, 'tpss')
        for cls in (uks_g.GTensor, uks_esr.ESR):
            with self.subTest(cls=cls.__name__):
                self.assertRaises(NotImplementedError, cls(mf).kernel)

    def test_meta_gga_shielding_still_works(self):
        mf = _ks(mol, 'tpss')
        obj = nmr.RKS(mf)
        self.assertEqual(obj.tau_gauge, 'dobson')
        self.assertTrue(numpy.isfinite(obj.kernel()).all())
        obj.tau_gauge = 'wrong'
        self.assertRaises(ValueError, obj.kernel)

    def test_complex_reference_refused(self):
        mf = scf.RHF(mol).run()
        phase = numpy.exp(1j * numpy.linspace(0.1, 1.3, mf.mo_coeff.shape[1]))
        mixed = mf.mo_coeff * phase
        mixed[:, 0] += 0.2j * mixed[:, 1]
        for cls in (nmr.RHF, mag_rhf.Magnetizability, nsr_rhf.NSR,
                    rotg_rhf.RotationalGTensor):
            mf.mo_coeff = mf.mo_coeff.real
            obj = cls(mf)                       # real reference accepted
            mf.mo_coeff = mixed
            with self.subTest(cls=cls.__name__):
                self.assertRaises(NotImplementedError, cls, mf)
                self.assertRaises(NotImplementedError, obj.kernel)
                self.assertRaises(NotImplementedError, mf.NMR)

    def test_london_reference_refused(self):
        # a class of the module pyscf.london, whatever its orbitals
        London = type('RHF', (scf.hf.RHF,), {'__module__': 'pyscf.london.scf'})
        mf = London(mol).run()
        self.assertRaises(NotImplementedError, rhf_nmr.check_field_free_reference, mf)
        for cls in (nmr.RHF, mag_rhf.Magnetizability):
            self.assertRaises(NotImplementedError, cls, mf)
        self.assertRaises(NotImplementedError, mf.NMR)


if __name__ == '__main__':
    print('Shared helpers of the magnetic response properties')
    unittest.main()
