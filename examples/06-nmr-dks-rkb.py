#!/usr/bin/env python3
"""Stage 1 DKS shieldings (RKB, common gauge origin) for comparison with DIRAC.

usage: 06-nmr-dks-rkb.py geometry.xyz XC GX GY GZ [basis]
  XC      PySCF functional, e.g. "lda,vwn" or "pbe,pbe"
  G*      gauge origin in bohr
Prints the tensors for both spin-density definitions (beta Sigma, Sigma),
the uncoupled result (no kernel) and writes stage1_<xc>.json.
Needs mariavd/pyscf-properties with pyscf/prop/nmr/dks.py (PR 7).
"""
import json, sys
import numpy as np
from pyscf import dft, gto
from pyscf.prop import nmr

xyz, xc = sys.argv[1], sys.argv[2]
orig = tuple(float(x) for x in sys.argv[3:6])
basis = sys.argv[6] if len(sys.argv) > 6 else 'unc-cc-pvdz'
mol = gto.M(atom=xyz, basis=basis, verbose=4)   # point nuclei
mf = dft.dks.UDKS(mol)
mf.xc = xc
mf.grids.atom_grid = (250, 974)
mf.grids.prune = None
mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
mf.kernel()
assert mf.converged
out = {'xc': xc, 'basis': basis, 'gauge_origin_bohr': orig, 'e_tot': mf.e_tot,
       'atoms': [mol.atom_symbol(i) for i in range(mol.natm)]}
for label, kw in (('betasigma', {}), ('sigma', {'spin_density': 'sigma'}),
                  ('uncoupled', {'cphf': False})):
    obj = nmr.DKS(mf)
    obj.mb, obj.gauge_orig, obj.conv_tol = 'RKB', orig, 1e-10
    obj.verbose = 0
    obj.__dict__.update(kw)
    s = obj.kernel()
    out[label] = s.tolist()
    np.set_printoptions(precision=5, suppress=True, linewidth=120)
    print('\n==', label, '(rows: field direction, columns: nuclear moment), ppm')
    for i in range(mol.natm):
        print(mol.atom_symbol(i), 'iso %.5f' % (np.trace(s[i]) / 3))
        print(s[i])
print('\nE(DKS) = %.10f' % mf.e_tot)
json.dump(out, open('stage1_%s.json' % xc.replace(',', '_'), 'w'), indent=1)
