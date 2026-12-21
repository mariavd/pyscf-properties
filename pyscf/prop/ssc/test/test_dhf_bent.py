#!/usr/bin/env python
'''4c (DHF) spin-spin coupling of a non-linear molecule.

The induced potential of DHF is only R-linear, so the complex Krylov
solver that ssc/dhf.py used before stalled for bent molecules (HOF:
relative residual ~5e-3, tensors 2e-4 off and orientation dependent).
'''
import unittest
import numpy
from pyscf import gto, scf
from pyscf.prop.ssc import dhf as ssc_dhf

XYZ = numpy.array([[0, 0, 0], [0.967, 0, 0], [-0.342, 1.379, 0]])   # O, H, F
# rotation by Euler angles zyx = (37, 51, -23) degrees
def _rot():
    def rz(a): c, s = numpy.cos(a), numpy.sin(a); return numpy.array([[c,-s,0],[s,c,0],[0,0,1]])
    def ry(a): c, s = numpy.cos(a), numpy.sin(a); return numpy.array([[c,0,s],[0,1,0],[-s,0,c]])
    def rx(a): c, s = numpy.cos(a), numpy.sin(a); return numpy.array([[1,0,0],[0,c,-s],[0,s,c]])
    d = numpy.radians
    return rz(d(37)) @ ry(d(51)) @ rx(d(-23))
ROT = _rot()


def _ssc(coords, mb, nuc_pair):
    mol = gto.M(atom=[['O', coords[0]], ['H', coords[1]], ['F', coords[2]]],
                basis='sto-3g', verbose=0)
    mf = scf.dhf.DHF(mol)
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.kernel()
    obj = ssc_dhf.SSC(mf)
    obj.mb = mb
    obj.cphf = True
    obj.conv_tol = 1e-10
    obj.max_cycle_cphf = 200
    obj.nuc_pair = nuc_pair
    mo1 = obj.solve_mo1()[0]
    e11 = obj.kernel(mo1=mo1)
    # true residual of (e_a - e_i) x + v(x) = -h1 (before the RMB shift)
    return mf, obj, numpy.asarray(e11), mo1


class KnownValues(unittest.TestCase):
    def test_rkb_residual_and_rotation(self):
        pairs = [(1, 0), (2, 0), (2, 1)]
        mf, obj, e1, mo1 = _ssc(XYZ, 'RKB', pairs)
        occ = mf.mo_occ > 0
        atmlst = sorted(set(j for i, j in pairs))
        h1 = numpy.asarray(ssc_dhf.make_h1(mf.mol, mf.mo_coeff, mf.mo_occ, atmlst))
        vind = ssc_dhf.gen_vind(mf, mf.mo_coeff, mf.mo_occ)
        eai = mf.mo_energy[~occ][:, None] - mf.mo_energy[occ]
        res = eai * mo1 + vind(mo1).reshape(mo1.shape) + h1
        rel = (numpy.linalg.norm(res.reshape(len(h1), -1), axis=1)
               / numpy.linalg.norm(h1.reshape(len(h1), -1), axis=1))
        self.assertLess(rel.max(), 1e-8)

        e2 = _ssc(XYZ @ ROT.T, 'RKB', pairs)[2]
        e2 = numpy.einsum('ai,kab,bj->kij', ROT, e2, ROT)
        self.assertLess(abs(e1 - e2).max() / abs(e1).max(), 1e-7)

    def test_rmb_pairs_not_from_atom_0(self):
        # the RMB correction used the atom number as the index of mo1
        e_all = _ssc(XYZ, 'RMB', [(1, 0), (2, 0), (2, 1)])[2]
        e_one = _ssc(XYZ, 'RMB', [(0, 2)])[2]
        # K(0,2) is the transpose of K(2,0)
        self.assertLess(abs(e_one[0] - e_all[1].T).max() / abs(e_all[1]).max(), 1e-6)


if __name__ == '__main__':
    unittest.main()
