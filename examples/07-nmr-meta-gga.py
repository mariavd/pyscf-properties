#!/usr/bin/env python
'''
NMR shieldings with meta-GGA functionals (London orbitals).

The kinetic energy density tau is not gauge invariant in a magnetic field.
The attribute tau_gauge of the NMR object chooses the generalization:

  'dobson'  tau - |j_p|^2/2n, j_p the paramagnetic current density (default).
            The response couples to the induced current density, so the
            first-order equations are solved iteratively also for pure
            functionals.
  'ms'      1/2 sum |(p + A) phi|^2 with the vector potential of the external
            field (Maximoff and Scuseria).
  'none'    the field-free tau: depends on the gauge origin, for tests only.

For unrestricted Kohn-Sham the same forms are used for each spin; the
result is the orbital part of the shielding of an open-shell molecule.
'''

from pyscf import gto, dft
from pyscf.prop import nmr  # noqa: F401

mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='def2-svp')
mf = dft.RKS(mol)
mf.xc = 'tpss'
mf.grids.level = 4
mf.kernel()

for tau_gauge in ('dobson', 'ms'):
    obj = mf.NMR()
    obj.tau_gauge = tau_gauge
    sigma = obj.kernel()
    print(tau_gauge, 'isotropic shieldings (ppm):',
          sigma.trace(axis1=1, axis2=2) / 3)

mol = gto.M(atom='N 0 0 0; H 0 0.803 0.633; H 0 -0.803 0.633', basis='def2-svp', spin=1)
mf = dft.UKS(mol)
mf.xc = 'tpssh'
mf.grids.level = 4
mf.kernel()
print('NH2, orbital shieldings (ppm):',
      mf.NMR().kernel().trace(axis1=1, axis2=2) / 3)
