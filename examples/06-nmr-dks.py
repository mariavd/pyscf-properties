#!/usr/bin/env python3
"""Four-component Dirac-Kohn-Sham shieldings (experimental), in a form
that is easy to compare with DIRAC and ReSpect.

usage: 06-nmr-dks.py geometry.xyz XC [--basis B] [--mb RMB|RKB]
                     [--gauge X Y Z] [--grid NRAD NANG]

  XC        PySCF functional, e.g. "lda,vwn", "pbe,pbe", "pbe0"
  --gauge   common gauge origin in bohr; London orbitals if absent
Prints the tensors for both spin-density definitions (beta Sigma, Sigma)
and without the kernel response, and writes dks_<xc>_<mb>_<gauge>.json.
Point nuclei, Dirac-Coulomb with full (SS|SS).
"""
import argparse, json
import numpy as np
from pyscf import dft, gto
from pyscf.prop import nmr

p = argparse.ArgumentParser()
p.add_argument('xyz')
p.add_argument('xc')
p.add_argument('--basis', default='unc-cc-pvdz')
p.add_argument('--mb', default='RMB')
p.add_argument('--gauge', nargs=3, type=float)
p.add_argument('--grid', nargs=2, type=int, default=(250, 974))
a = p.parse_args()
orig = tuple(a.gauge) if a.gauge else None

mol = gto.M(atom=a.xyz, basis=a.basis, verbose=4)
mf = dft.dks.UDKS(mol)
mf.xc = a.xc
mf.grids.atom_grid = tuple(a.grid)
mf.grids.prune = None
mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
mf.kernel()
assert mf.converged
out = {'xc': a.xc, 'basis': a.basis, 'mb': a.mb, 'gauge_origin_bohr': orig,
       'e_tot': mf.e_tot, 'atoms': [mol.atom_symbol(i) for i in range(mol.natm)]}
np.set_printoptions(precision=5, suppress=True, linewidth=120)
for label, kw in (('betasigma', {}), ('sigma', {'spin_density': 'sigma'}),
                  ('uncoupled', {'cphf': False})):
    obj = nmr.DKS(mf)
    obj.mb, obj.gauge_orig, obj.conv_tol = a.mb, orig, 1e-10
    obj.verbose = 0
    obj.__dict__.update(kw)
    s = obj.kernel()
    out[label] = s.tolist()
    print('\n==', label, '(rows: field direction, columns: nuclear moment), ppm')
    for i in range(mol.natm):
        print(mol.atom_symbol(i), 'iso %.5f' % (np.trace(s[i]) / 3))
        print(s[i])
print('\nE(DKS) = %.10f' % mf.e_tot)
tag = '%s_%s_%s' % (a.xc.replace(',', '_'), a.mb, 'cgo' if orig else 'london')
json.dump(out, open('dks_%s.json' % tag, 'w'), indent=1)
