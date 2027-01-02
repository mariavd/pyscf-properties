#!/usr/bin/env python
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

'''
Open-shell (Kramers-unrestricted) Dirac-Hartree-Fock: g tensor, hyperfine
tensors and NMR shieldings of paramagnetic molecules. Experimental.

The ground level of a molecule with unpaired electrons is treated as an
effective spin S. Three determinants are converged with the magnetisation
along x, y and z. Their zero-field densities give the g tensor and the
hyperfine tensors as expectation values. The shielding is

    sigma(T) = sigma_orb - S(S+1)/(6 kT) g A' ,

where A' is the hyperfine tensor without alpha^2 and the nuclear g factor, and sigma_orb is
the linear response. A field perpendicular to the magnetisation of a
determinant turns its spin at no cost in energy, which the second term
already describes. So each determinant is used only with the one field
direction that exerts no torque on it (close to its magnetisation), with the
two spin-rotation modes removed from the response equations, and sigma_orb
follows from the three results by linearity in the field.

The determinants are magnetised along the principal axes of g g^T, so that
the tensors turn with the molecule. With London orbitals g is the derivative
of the energy in the field-dependent basis, and g, the hyperfine tensors and
the shieldings do not depend on where the molecule is. Two things differ
from a closed shell there: the zero-field density carries a current, so the
London phases give it a first-order charge density with a Coulomb potential
(giao_density_coulomb, and rmb_coulomb_correction for the magnetic balance);
and the component of the response along the spin
rotations, which the equations leave open, is set to zero in the gauge with
the origin at the centre of nuclear charge. Moving that reference point by
1 bohr changes sigma_orb of N in NH2 by 0.002 ppm (STO-3G): a determinant
is a state of an effective spin only up to terms of second order in the
spin-orbit coupling.

Limits: Hartree-Fock here, Kohn-Sham in pyscf.prop.nmr.dks_ku; one
Kramers-unrestricted determinant per direction (no orbital degeneracy);
Dirac-Coulomb with (SS|SS).

Higher spin (S >= 1): the high-spin determinant with 2S unpaired electrons
is used in the same way, with g and the hyperfine tensors per unit of S.
The three determinants then differ in energy by the zero-field splitting
(zero_field_splitting gives an estimate), and the spin-rotation modes have
Hessian values of that size instead of zero. The thermal average neglects
the splitting, so it holds where the splitting is small against kT; kernel
warns otherwise. A determinant along a direction that is not a principal
axis of the splitting is held there by the constraint of constrain_spin.

Heavy elements: an isolated doublet has the same energy for every direction
of its spin, but that of a determinant depends on the direction, in second
order of the spin-orbit coupling. The energies of the spin rotations
(soft_mode_energies in info) then differ from zero: 1e-4 hartree in TeH2+,
2e-3 in BiH2, 4e-3 in PoH2+. They do not enter the results, which are still
useful: a determinant along a tilted direction differs from the prediction
of the three determinants by 0.1 to 0.3 % of the largest element of
sigma_orb of the heavy atom in TeH2+, and by 1 to 2 % in BiH2 and PoH2+.
Above SOFT_MODE_MAX kernel stops, above SOFT_MODE_WARN it warns. The energy is a
poor measure of the accuracy: with only 2e-4 hartree, SeH2+ opened to 150
degrees has an error of 2.4 %. PNMR.tilted_direction_check measures it, for
the cost of one more determinant.

Derivation and checks: "Magnetically induced currents of open-shell
molecules at the relativistic level" (GIMIC project, 25 December 2026).
'''

from functools import reduce
import numpy
from pyscf import lib, scf
from pyscf.lib import logger
from pyscf.data import nist
from pyscf.data.gyro import get_nuc_g_factor
from pyscf.prop.nmr import dhf as dhf_nmr

PAULI = numpy.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
KB_HARTREE = nist.BOLTZMANN / nist.HARTREE2J
# Largest energy (hartree) accepted for a spin-rotation mode. It is never part
# of the results. Tested up to 3.6e-3 (PoH2+); real excitations start at 3e-2
# to 1e-1 in the molecules tested.
SOFT_MODE_MAX = 5e-3
# Energy of a spin-rotation mode above which kernel warns.
SOFT_MODE_WARN = 1e-3
# Smallest overlap of the modes with the rotations of the spin: 1 in light
# molecules, 0.73 in PoH2+, below 0.1 for a rotation of a degenerate orbital.
SOFT_MODE_OVERLAP = .5


def effective_spin(mol):
    '''S of the high-spin determinant: half the number of unpaired electrons.'''
    if mol.spin <= 0:
        raise ValueError('An open-shell molecule (mol.spin > 0) is required')
    return mol.spin * .5


def magnetised_guess(mol, direction, uhf=None):
    '''Four-component density matrix whose spin density is that of an
    unrestricted Hartree-Fock calculation, quantised along direction.'''
    u = numpy.asarray(direction, float)
    u = u / numpy.linalg.norm(u)
    if uhf is None:
        uhf = scf.UHF(mol).run(conv_tol=1e-11, verbose=0)
        if not uhf.converged:
            raise RuntimeError('The unrestricted starting calculation did not converge')
    da, db = uhf.make_rdm1()
    su = numpy.einsum('x,xst->st', u, PAULI)
    d = numpy.kron(numpy.eye(2), (da + db) * .5) + numpy.kron(su, (da - db) * .5)
    c = numpy.vstack(mol.sph2spinor_coeff())
    n2c = mol.nao_2c()
    dm = numpy.zeros((n2c * 2, n2c * 2), complex)
    dm[:n2c,:n2c] = reduce(numpy.dot, (c.conj().T, d, c))
    return dm


def constrain_spin(mf, sigma):
    '''Hold the direction of the magnetisation during the SCF iterations.

    In mean-field theory the energy depends a little on the direction of the
    magnetisation (1e-8 hartree in NH2 with Hartree-Fock, 1e-7 with LDA), so
    away from the stationary directions the orbital gradient keeps a
    component that turns the spin, and the iterations go on turning it
    slowly without ever converging. The Fock matrix therefore gets the term
    -lambda.Sigma, with lambda chosen in every iteration so that no torque is
    left,

        d E / d theta_k = Im Tr[F S^-1 Sigma_k D] = 0 ,

    for the rotations exp(-i theta_k Sigma_k / 2). The converged determinant
    is the stationary point of the energy for its direction of the
    magnetisation: the exact SCF solution in the field lambda, which acts on
    the spin only, is perpendicular to the magnetisation and is of the size
    of that anisotropy. lambda is kept in mf.spin_constraint.

    sigma: matrices of the spin operator in the basis of the Fock matrix.
    '''
    get_fock0 = mf.get_fock
    cache = {}

    def get_fock(h1e=None, s1e=None, vhf=None, dm=None, *args, **kwargs):
        if h1e is None:
            h1e = mf.get_hcore()
        if s1e is None:
            s1e = mf.get_ovlp()
        if dm is None:
            dm = mf.make_rdm1()
        if vhf is None:
            vhf = mf.get_veff(mf.mol, dm)
        if 'sinv_sigma' not in cache:
            cache['sinv_sigma'] = numpy.array([numpy.linalg.solve(s1e, x) for x in sigma])
        a = numpy.array([x.dot(dm) for x in cache['sinv_sigma']])
        tau = numpy.einsum('pq,kqp->k', h1e + numpy.asarray(vhf), a).imag
        m = numpy.einsum('jpq,kqp->kj', sigma, a).imag
        lam = numpy.linalg.lstsq(m, tau, rcond=1e-6)[0]
        mf.spin_constraint = lam
        return get_fock0(h1e - numpy.einsum('j,jpq->pq', lam, sigma), s1e, vhf, dm,
                         *args, **kwargs)
    mf.get_fock = get_fock
    mf.spin_constraint = numpy.zeros(3)
    return mf


def reference(mol, direction, uhf=None, conv_tol=1e-12, conv_tol_grad=1e-8,
              max_cycle=200, verbose=0, mf=None):
    '''Converged Kramers-unrestricted DHF determinant magnetised along
    direction (see constrain_spin). mf: another
    four-component mean-field object to converge instead (Kohn-Sham).'''
    if mf is None:
        mf = scf.dhf.DHF(mol)
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = max_cycle
    mf.direct_scf_tol = min(mf.direct_scf_tol, 1e-15)
    mf.verbose = verbose
    constrain_spin(mf, spin_matrices(mol))
    mf.kernel(magnetised_guess(mol, direction, uhf))
    if mf.mo_coeff.shape[1] != mf.mo_coeff.shape[0]:
        raise RuntimeError(
            'DHF removed %d of %d spinors by its overlap cutoff, which breaks '
            'the kinetic balance (PySCF 2.13-2.15). Use a PySCF with the fix, '
            'or set pyscf.scf.hf.remove_overlap_zero_eigenvalue = False.'
            % (mf.mo_coeff.shape[0] - mf.mo_coeff.shape[1], mf.mo_coeff.shape[0]))
    if not mf.converged:
        raise RuntimeError('DHF did not converge for the magnetisation along %s'
                           % (direction,))
    return mf


def spin_matrices(mol):
    '''Matrices of the four-component spin operator Sigma_x,y,z.'''
    c = lib.param.LIGHT_SPEED
    n2c = mol.nao_2c()
    s = numpy.zeros((3, n2c * 2, n2c * 2), complex)
    s[:,:n2c,:n2c] = mol.intor('int1e_sigma_spinor', comp=3)
    s[:,n2c:,n2c:] = .25 / c**2 * mol.intor('int1e_spsigmasp_spinor', comp=3)
    return s


def magnetisation(mf, dm0=None):
    '''<Sigma>: twice the spin expectation value of the determinant.'''
    if dm0 is None:
        dm0 = mf.make_rdm1()
    return numpy.einsum('xij,ji->x', spin_matrices(mf.mol), dm0).real


def zeeman_expectation(mf, gauge_orig=(0, 0, 0), dm0=None):
    '''dE/dB_b of the determinant at zero field.'''
    if dm0 is None:
        dm0 = mf.make_rdm1()
    log = logger.Logger(mf.stdout, logger.QUIET)
    h10 = dhf_nmr.make_h10rkb(mf.mol, None, gauge_orig, False, log)
    return numpy.einsum('xij,ji->x', h10, dm0).real


def giao_density_coulomb(mol, dm):
    '''Coulomb matrix of the first-order charge density that London orbitals
    give with the zero-field density, J_kl = sum_ij D_ji (g ij|kl). It
    vanishes for a closed shell, which is why pyscf.prop.nmr.dhf has no such
    term; an open shell carries a current at zero field and needs it.'''
    from pyscf.scf import _vhf
    if not dm.any():
        return numpy.zeros((3,)+dm.shape, dtype=numpy.complex128)
    c1 = .5 / lib.param.LIGHT_SPEED
    n2c = dm.shape[0] // 2
    dmll = dm[:n2c,:n2c].copy()
    dmss = dm[n2c:,n2c:].copy()
    vj = numpy.zeros((3,n2c*2,n2c*2), dtype=numpy.complex128)
    arg = (3, mol._atm, mol._bas, mol._env)

    def contract(fn, intor, dms):
        v = numpy.asarray(fn(intor, 'a4ij', ('ji->s2kl',), dms, *arg))
        return v.reshape(3, n2c, n2c)
    vj[:,:n2c,:n2c] = contract(_vhf.rdirect_mapdm, 'int2e_g1_spinor', dmll)
    vj[:,n2c:,n2c:] = contract(_vhf.rdirect_mapdm, 'int2e_spgsp1spsp2_spinor', dmss) * c1**4
    vj[:,n2c:,n2c:] += contract(_vhf.rdirect_bindm, 'int2e_g1spsp2_spinor', (dmll,)) * c1**2
    vj[:,:n2c,:n2c] += contract(_vhf.rdirect_bindm, 'int2e_spgsp1_spinor', (dmss,)) * c1**2
    for i in range(3):
        vj[i] = lib.hermi_triu(vj[i], 1)
    return vj


def rmb_coulomb_correction(mol, dm, key='giao'):
    '''What the Coulomb part of dhf._call_rmb_vhf1 lacks for a density
    matrix that is not symmetric under time reversal (zero for a closed
    shell). Two terms: the Coulomb matrix of the first-order charge density
    of the magnetic balance, sum_ij D_ji (d ij|kl), is Hermitian for the
    time-odd part of D, where the closed-shell code fills it as
    anti-Hermitian so that it cancels; and the potential of the zero-field
    density on the derivative pair must come from the time-even part of D
    only, since the time-odd part has no charge density.'''
    from pyscf.scf import _vhf
    from pyscf.scf.dhf import time_reversal_matrix
    if not dm.any():
        return numpy.zeros((3,)+dm.shape, dtype=numpy.complex128)
    c1 = .5 / lib.param.LIGHT_SPEED
    n2c = dm.shape[0] // 2
    tdm = time_reversal_matrix(mol, dm)
    even, odd = (dm + tdm) * .5, (dm - tdm) * .5
    arg = (3, mol._atm, mol._bas, mol._env)

    def coulomb(d_density, d_potential, hermi):
        # d_density: contracted with the derivative pair ('ji->s2kl');
        # d_potential: contracted with the other pair ('lk->s1ij')
        vj = numpy.zeros((3,n2c*2,n2c*2), dtype=numpy.complex128)
        vx = _vhf.rdirect_bindm('int2e_'+key+'_sa10sp1spsp2_spinor', 's2kl',
                                ('ji->s2kl', 'lk->s1ij'),
                                (d_density[n2c:,n2c:].copy(), d_potential[n2c:,n2c:].copy()),
                                *arg) * c1**4
        for i in range(3):
            vx[0,i] = lib.hermi_triu(vx[0,i], hermi)
        vj[:,n2c:,n2c:] = vx[0] + vx[1]
        vx = _vhf.rdirect_bindm('int2e_'+key+'_sa10sp1_spinor', 's2kl',
                                ('lk->s1ij', 'ji->s2kl'),
                                (d_potential[:n2c,:n2c].copy(), d_density[n2c:,n2c:].copy()),
                                *arg) * c1**2
        for i in range(3):
            vx[1,i] = lib.hermi_triu(vx[1,i], hermi)
        vj[:,n2c:,n2c:] += vx[0]
        vj[:,:n2c,:n2c] += vx[1]
        return vj + vj.conj().transpose(0, 2, 1)
    return coulomb(odd, even, 1) - coulomb(dm, dm, 2)


def nuclear_charge_centre(mol):
    z = mol.atom_charges()
    return numpy.einsum('i,ix->x', z, mol.atom_coords()) / z.sum()


def ket_derivative_overlap(mol, mb='RMB', origin=(0, 0, 0)):
    '''<chi_mu | d chi_nu / dB_b> for London orbitals (with the magnetic
    balance mb) in the gauge with the given origin: the phase of function
    nu is -(i/2) B x (R_nu - origin) . r. With the origin at (0, 0, 0),
    adding the Hermitian conjugate gives make_s10.'''
    n2c = mol.nao_2c()
    c = lib.param.LIGHT_SPEED
    centre = numpy.zeros((n2c, 3))
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_2c_by_atom()):
        centre[p0:p1] = mol.atom_coord(ia) - numpy.asarray(origin)
    eps = numpy.zeros((3, 3, 3))
    eps[0,1,2] = eps[1,2,0] = eps[2,0,1] = 1
    eps[0,2,1] = eps[2,1,0] = eps[1,0,2] = -1

    def phase(r):       # -(i/2) (R_nu x r)_b
        return -.5j * numpy.einsum('bcd,nc,dmn->bmn', eps, centre, r)
    s01 = numpy.zeros((3, 2*n2c, 2*n2c), complex)
    with mol.with_common_origin((0, 0, 0)):
        s01[:,:n2c,:n2c] = phase(mol.intor('int1e_r_spinor', 3))
        s01[:,n2c:,n2c:] = phase(mol.intor('int1e_sprsp_spinor', 3)) * (.25/c**2)
    if dhf_nmr._balance(mb) == 'RMB':
        t1 = mol.intor('int1e_giao_sa10sp_spinor', 3)
        s01[:,n2c:,n2c:] += t1.conj().transpose(0, 2, 1) * (.25/c**2)
    return s01


def hyperfine_expectation(mf, atm_id, dm0=None):
    '''dE/dmu_v of the determinant, in units of alpha^2, for the magnetic
    moment mu of nucleus atm_id.'''
    if dm0 is None:
        dm0 = mf.make_rdm1()
    mol = mf.mol
    n2c = mol.nao_2c()
    with mol.with_rinv_origin(mol.atom_coord(atm_id)):
        t1 = mol.intor('int1e_sa01sp_spinor', 3)
    h01 = numpy.zeros((3, n2c * 2, n2c * 2), complex)
    h01[:,:n2c,n2c:] = .5 * t1
    h01[:,n2c:,:n2c] = .5 * t1.conj().transpose(0, 2, 1)
    return numpy.einsum('xij,ji->x', h01, dm0).real


def unmix(directions, values):
    '''values[i] were computed for the unit vectors directions[i] and depend
    linearly on the direction. Returns the values for x, y, z.'''
    m = numpy.asarray(directions, float)
    return numpy.tensordot(numpy.linalg.inv(m), numpy.asarray(values), axes=1)


def _induced_potentials(objs, mo1s):
    '''Virtual and occupied rows of the induced potential for the first-order
    orbitals mo1s[i], shape (nset_i, nmo, nocc), of the determinants objs[i].
    All density matrices share one evaluation of the two-electron integrals.'''
    c1s, dm1 = [], []
    for obj, mo1 in zip(objs, mo1s):
        c = obj._scf.mo_coeff
        co = numpy.asarray(c[:,obj._occ], order='C')
        mo1 = numpy.asarray(mo1).reshape(-1, c.shape[1], co.shape[1])
        c1 = numpy.array([lib.dot(c, numpy.asarray(x, order='C')) for x in mo1])
        d = numpy.array([lib.dot(x, co.conj().T) for x in c1])
        c1s.append(c1)
        dm1.append(d + d.conj().transpose(0, 2, 1))
    mf = objs[0]._scf
    dm1 = numpy.concatenate(dm1)
    vj, vk = mf.get_jk(mf.mol, dm1, hermi=1,
                       with_k=any(obj._exact_exchange() for obj in objs))
    if vk is None:
        vk = numpy.zeros_like(vj)
    out = []
    p1 = 0
    for obj, c1 in zip(objs, c1s):
        p0, p1 = p1, p1 + len(c1)
        c = obj._scf.mo_coeff
        co = numpy.asarray(c[:,obj._occ], order='C')
        v = obj._coulomb_exchange(vj[p0:p1], vk[p0:p1])
        v1 = numpy.array([lib.dot(x, co) for x in v])
        obj._add_kernel(c1, v1)
        bra = numpy.asarray(c.conj().T, order='C')
        out.append(numpy.array([lib.dot(bra, x) for x in v1]))
    return out


def _hessians(objs, vs):
    '''hessian(v) for pairs of a determinant and a vector. Vectors of the
    same determinant are treated together.'''
    groups = []
    for i, obj in enumerate(objs):
        for g in groups:
            if objs[g[0]] is obj:
                g.append(i)
                break
        else:
            groups.append([i])
    xs = [numpy.concatenate([objs[g[0]]._unpack(vs[i]) for i in g]) for g in groups]
    out = [None] * len(objs)
    for g, x, v1 in zip(groups, xs, _induced_potentials([objs[g[0]] for g in groups], xs)):
        obj = objs[g[0]]
        for k, i in enumerate(g):
            out[i] = obj._pack(obj._gap * x[k,obj._vir] + v1[k,obj._vir])
    return out


def _solve(objs, bs, modes, tol=1e-10, max_cycle=200):
    '''Solve hessian(x) = b in the complement of the columns of modes (or
    None) for several determinants or right-hand sides in lockstep. Returns
    a list of x and relative residual.'''
    dinv = [obj._pack((1 / obj._gap) * (1 + 1j)) for obj in objs]

    def proj(k, v):
        if modes[k] is None:
            return v
        return v - modes[k].dot(modes[k].T.dot(v))

    def op(x, idx):
        hv = _hessians([objs[k] for k in idx], [proj(k, v) for k, v in zip(idx, x)])
        y = []
        for k, v, h in zip(idx, x, hv):
            h = dinv[k] * proj(k, h)
            if modes[k] is not None:
                h = h + modes[k].dot(modes[k].T.dot(v))
            y.append(h)
        return numpy.array(y)
    pb = [proj(k, b) for k, b in enumerate(bs)]
    rhs = numpy.array([d * b for d, b in zip(dinv, pb)])
    x = dhf_nmr._gmres_lockstep(op, rhs, tol, max_restarts=max_cycle)[0]
    x = [proj(k, v) for k, v in enumerate(x)]
    todo = [k for k, b in enumerate(rhs) if b.any()]
    res = [0.] * len(objs)
    if todo:
        for k, h in zip(todo, _hessians([objs[k] for k in todo], [x[k] for k in todo])):
            res[k] = (numpy.linalg.norm(dinv[k] * (proj(k, h) - pb[k]))
                      / numpy.linalg.norm(rhs[k]))
    return list(zip(x, res))


def _soft_modes(objs, tol=1e-8):
    '''soft_modes of several determinants.'''
    modes, dinv, start = [], [], []
    for obj in objs:
        gen = [obj._pack(x) for x in obj._spin_rotations()]
        u, sv, _ = numpy.linalg.svd(numpy.array(gen).T, full_matrices=False)
        if sv[1] < 1e-3:
            raise RuntimeError('No spin-rotation modes found: is this an open shell?')
        modes.append(u[:,:2])
        start.append(u[:,:2])
        dinv.append(obj._pack((1 / obj._gap) * (1 + 1j)))
    ws = [None] * len(objs)
    active = list(range(len(objs)))
    for it in range(8):
        hvs = _hessians([objs[i] for i in active for k in range(2)],
                        [modes[i][:,k] for i in active for k in range(2)])
        todo, rhs, worst = [], [], 0
        for n, i in enumerate(active):
            hv = numpy.array(hvs[2*n:2*n+2]).T
            w, r = numpy.linalg.eigh(modes[i].T.dot(hv))
            modes[i], hv = modes[i].dot(r), hv.dot(r)
            ws[i] = w
            # residual in units of the orbital rotation it would cause
            res = numpy.linalg.norm(dinv[i][:,None] * (hv - modes[i] * w))
            if not res < tol:
                worst = max(worst, res)
                todo.append(i)
                rhs += [-hv[:,0], -hv[:,1]]
        active = todo
        if not active:
            break
        # correction in the complement of the current vectors
        # (Jacobi-Davidson with shift zero): well conditioned
        sol = _solve([objs[i] for i in active for k in range(2)], rhs,
                     [modes[i] for i in active for k in range(2)], tol=1e-4)
        for n, i in enumerate(active):
            vecs = [modes[i][:,k] + sol[2*n+k][0] for k in range(2)]
            modes[i] = numpy.linalg.qr(numpy.array(vecs).T)[0]
    else:
        raise RuntimeError('Spin-rotation modes not converged: residual %.1e' % worst)
    for u, q, w in zip(start, modes, ws):
        _check_soft_modes(u, q, w)
    return list(zip(modes, ws))


def _check_soft_modes(start, modes, w):
    '''Are the modes with the Hessian values w rotations of the spin, the
    vectors start, and is their energy in the tested range?'''
    overlap = numpy.linalg.svd(start.T.dot(modes))[1].min()
    if overlap < SOFT_MODE_OVERLAP:
        raise RuntimeError(
            'The lowest modes of the orbital Hessian (%.1e and %.1e hartree) are not '
            'rotations of the spin: overlap %.2f, at least %.2f is needed. The '
            'usual reason is an orbitally degenerate or nearly degenerate ground '
            'state (linear radicals with a Pi state, atoms with an open p or d '
            'shell), which one determinant per spin direction cannot describe. '
            'Check the orbital energies and the occupation; such a state needs '
            'a multi-reference method.' % (w[0], w[1], overlap, SOFT_MODE_OVERLAP))
    if abs(w).max() > SOFT_MODE_MAX:
        raise RuntimeError(
            'Rotating the spin of the determinant changes the energy too much: '
            'Hessian values %.1e and %.1e hartree, limit SOFT_MODE_MAX = %.1e. '
            'The results were tested only below this limit. Possible reasons: '
            'strong spin-orbit coupling, a large zero-field splitting, or an SCF '
            'solution that is not the ground state. Check the SCF solution. To '
            'continue, raise pyscf.prop.nmr.dhf_ku.SOFT_MODE_MAX and measure the '
            'error with PNMR.tilted_direction_check().' % (w[0], w[1], SOFT_MODE_MAX))


def torque_free_responses(objs, tol=1e-10, max_cycle=200):
    '''torque_free_response of several determinants of one molecule. The
    equations are independent, but share the two-electron integrals.'''
    for obj in objs:
        obj._setup()
    soft = _soft_modes(objs)
    start = [obj._torque_free_rhs(modes) for obj, (modes, w) in zip(objs, soft)]
    sol = _solve(objs, [b for f, b, aux in start], [modes for modes, w in soft],
                 tol, max_cycle)
    return [obj._finish_response(f, b, modes, w, x, res, tol, aux)
            for obj, (f, b, aux), (modes, w), (x, res) in zip(objs, start, soft, sol)]


class _Response(dhf_nmr.NMR):
    '''Linear response of one Kramers-unrestricted determinant.'''

    rotation_origin = None

    def _check_method(self, mf):
        dhf_nmr._check_method(mf)

    def _cache(self):
        '''Intermediates of the determinant, kept on the SCF object as long
        as its orbitals are the same.'''
        mf = self._scf
        cache = mf.__dict__.get('_ku_cache')
        if cache is None or cache['orbitals'] is not mf.mo_coeff:
            cache = mf._ku_cache = {'orbitals': mf.mo_coeff}
        return cache

    def get_fock(self, dm0=None, gauge_orig=None):
        '''First-order Fock matrix at fixed density matrix (default: that of
        the determinant, for which it is calculated only once).'''
        if gauge_orig is None:
            gauge_orig = self.gauge_orig
        if dm0 is None:
            cache = self._cache()
            key = ('fock', dhf_nmr._balance(self.mb),
                   None if gauge_orig is None else tuple(gauge_orig))
            if key not in cache:
                cache[key] = self._get_fock(self._scf.make_rdm1(), gauge_orig)
            return cache[key].copy()
        return self._get_fock(dm0, gauge_orig)

    def _get_fock(self, dm0, gauge_orig):
        h1 = self._fock_base(dm0, gauge_orig)
        if gauge_orig is None:
            h1 = h1 + giao_density_coulomb(self.mol, dm0)
        if dhf_nmr._balance(self.mb) == 'RMB':
            if gauge_orig is None:
                h1 = h1 + rmb_coulomb_correction(self.mol, dm0, 'giao')
            else:
                with self.mol.with_common_origin(gauge_orig):
                    h1 = h1 + rmb_coulomb_correction(self.mol, dm0, 'cg')
        return h1

    def _fock_base(self, dm0, gauge_orig):
        return dhf_nmr.get_fock(self, dm0, gauge_orig)

    def energy_derivative(self):
        '''dE/dB_b of the determinant at zero field, with the basis set of
        this object (London orbitals: independent of the origin).

            E1 = Tr[D (h1 + G1[D]/2)] - Tr[W S1]
        '''
        mf = self._scf
        dm0 = mf.make_rdm1()
        occ = mf.mo_occ > 0
        co = mf.mo_coeff[:,occ]
        w = (co * mf.mo_energy[occ]).dot(co.conj().T)
        f1 = self.get_fock()
        h1 = self.get_fock(numpy.zeros_like(dm0))
        s1 = self.get_ovlp(mf.mol)
        e1 = .5 * numpy.einsum('xij,ji->x', h1 + f1, dm0) - numpy.einsum('xij,ji->x', s1, w)
        return e1.real

    def _setup(self):
        mf = self._scf
        self._occ = mf.mo_occ > 0
        self._vir = ~self._occ
        dhf_nmr._spinor_masks(mf.mol, mf.mo_coeff, mf.mo_occ, mf.mo_energy)
        self._gap = mf.mo_energy[self._vir][:,None] - mf.mo_energy[self._occ]
        self._shape = (self._vir.sum(), self._occ.sum())

    def _with_setup(self):
        self._setup()
        return self

    def _pack(self, a):
        return numpy.concatenate([a.real.ravel(), a.imag.ravel()])

    def _unpack(self, v):
        v = v.reshape(2, *self._shape)
        mo1 = numpy.zeros((1, len(self._occ), self._shape[1]), complex)
        mo1[0,self._vir] = v[0] + 1j * v[1]
        return mo1

    def hessian(self, v):
        '''Orbital Hessian on the virtual-occupied rotations, stored as real
        and imaginary parts. It is symmetric in this representation.'''
        return _hessians([self], [v])[0]

    def solve(self, b, modes=None, tol=1e-10, max_cycle=200):
        '''Solve hessian(x) = b in the complement of the orthonormal columns
        of modes. Returns x and the relative residual.'''
        return _solve([self], [b], [modes], tol, max_cycle)[0]

    def _exact_exchange(self):
        '''Fraction of exact exchange.'''
        return 1

    def _coulomb_exchange(self, vj, vk):
        return vj - self._exact_exchange() * vk

    def _add_kernel(self, c1, v1):
        '''Add the contribution of an exchange-correlation kernel to v1, the
        induced potentials of the first-order orbitals c1 times the occupied
        orbitals.'''

    def _vind(self, mo1):
        return _induced_potentials([self], [mo1])[0].ravel()

    def induced_potential(self, dm1):
        '''Change of the Fock matrix for the Hermitian change dm1 of the
        density matrix.'''
        return self._scf.get_veff(self.mol, dm1, hermi=1)

    def _spin_rotations(self):
        '''Virtual-occupied blocks of the generators -i/2 Sigma_v of the
        rotations of the spin, the starting vectors of soft_modes.'''
        mf = self._scf
        c = mf.mo_coeff
        co, cv = c[:,self._occ], c[:,self._vir]
        # The four-component spin operator is not a symmetry: its matrix
        # elements with negative-energy states are not part of the modes.
        pos = (mf.mo_energy[self._vir] > -lib.param.LIGHT_SPEED**2)[:,None]
        return [-.5j * pos * reduce(numpy.dot, (cv.conj().T, s, co))
                for s in spin_matrices(mf.mol)]

    def _magnetisation(self):
        return magnetisation(self._scf)

    def _ket_derivative_overlap(self, origin):
        return ket_derivative_overlap(self.mol, self.mb, origin)

    def soft_modes(self, tol=1e-8):
        '''The two rotations of the magnetisation: orthonormal vectors (n, 2)
        and their Hessian eigenvalues. Started from the spin rotations
        -i/2 Sigma_v and refined to the near-null space of the Hessian.'''
        return _soft_modes([self], tol)[0]

    def rhs(self):
        '''Right-hand sides for the field along x, y, z and the fixed
        occupied-occupied parts of the first-order orbitals.'''
        mf = self._scf
        c = mf.mo_coeff
        co = c[:,self._occ]
        h1 = lib.einsum('xpq,pi,qj->xij', self.get_fock(), c.conj(), co)
        s1 = lib.einsum('xpq,pi,qj->xij', self.get_ovlp(mf.mol), c.conj(), co)
        hs = h1 - s1 * mf.mo_energy[self._occ]
        occ_part = numpy.zeros_like(h1)
        occ_part[:,self._occ] = -.5 * s1[:,self._occ]
        v1 = self._vind(occ_part).reshape(h1.shape)
        rhs = numpy.array([self._pack(-(hs[b,self._vir] + v1[b,self._vir]))
                           for b in range(3)])
        return rhs, occ_part

    def torque_free_response(self, tol=1e-10, max_cycle=200):
        '''First-order orbitals for the one field direction f that exerts no
        torque on the magnetisation of this determinant. For that direction
        the response contains no rotation of the spin, which belongs to the
        temperature-dependent part. Returns f (unit vector, close to the
        magnetisation), mo1 with shape (nmo, nocc) and diagnostics.'''
        return torque_free_responses([self], tol, max_cycle)[0]

    def _torque_free_rhs(self, modes):
        '''Field direction without a torque and its right-hand side.'''
        rhs, occ_part = self.rhs()
        # SCF gradient with the constraint on the spin direction, split
        # into the two soft rotations and the rest
        mf = self._scf
        grad = self._pack(reduce(numpy.dot, (mf.mo_coeff[:,self._vir].conj().T, self._zero_field_fock(),
                                             mf.mo_coeff[:,self._occ])))
        grad_soft = numpy.linalg.norm(modes.T.dot(grad))
        grad_rest = numpy.linalg.norm(grad - modes.dot(modes.T.dot(grad)))
        if grad_rest > 1e-6:
            raise RuntimeError('The determinant is not converged: orbital gradient %.1e '
                               'outside the spin rotations' % grad_rest)
        torque = modes.T.dot(rhs.T)                    # (2 modes, 3 field directions)
        _, sv, vt = numpy.linalg.svd(torque)
        f = vt[2]
        m = self._magnetisation()
        if f.dot(m) < 0:
            f = -f
        b = f.dot(rhs)
        return f, b, {'occ_part': occ_part, 'grad_soft': grad_soft,
                      'grad_rest': grad_rest, 'sv': sv}

    def _finish_response(self, f, b, modes, w, x, res, tol, aux):
        '''First-order orbitals and diagnostics from the solution x.'''
        mf = self._scf
        if self.gauge_orig is None:
            # The component along the spin rotations is not fixed by the
            # equations. It is zero for the first-order orbitals in the
            # gauge with the origin at the centre of nuclear charge (the
            # coefficients alone depend on where the molecule is, through
            # the phases of the London orbitals).
            c = self._scf.mo_coeff
            origin = self.rotation_origin
            if origin is None:
                origin = nuclear_charge_centre(self.mol)
            t = lib.einsum('xpq,pa,qi->xai', self._ket_derivative_overlap(origin),
                           c[:,self._vir].conj(), c[:,self._occ])
            x = x - modes.dot(modes.T.dot(self._pack(numpy.einsum('x,xai->ai', f, t))))
        if not res < max(tol, 1e-12) * 1e3:
            raise RuntimeError('Open-shell response not converged: relative '
                               'residual %.1e' % res)
        mo1 = self._unpack(x)[0] + numpy.einsum('x,xpi->pi', f, aux['occ_part'])
        info = {'spin_constraint': numpy.asarray(getattr(mf, 'spin_constraint', numpy.zeros(3))).tolist(),
                'scf_gradient_spin_rotation': float(aux['grad_soft']),
                'scf_gradient_rest': float(aux['grad_rest']),
                'soft_mode_energies': w.tolist(),
                'torque_singular_values': aux['sv'].tolist(),
                'residual_torque': float(numpy.linalg.norm(modes.T.dot(b))),
                'field': f.tolist(),
                'relative_residual': float(res)}
        return f, mo1, info

    def _zero_field_fock(self):
        return self._scf.get_fock()

    def shielding(self, f, mo1):
        '''sigma[K, moment] in ppm for the field direction f.'''
        mf = self._scf
        mo10 = numpy.zeros((3,) + mo1.shape, complex)
        mo10[0] = mo1
        unit_ppm = nist.ALPHA**2 * 1e6
        dia = self.dia(dm0=mf.make_rdm1(), gauge_orig=self.gauge_orig)
        para = dhf_nmr.para(self.mol, mo10, mf.mo_coeff, mf.mo_occ,
                            self.shielding_nuc, mf.mo_energy)[0]
        return (numpy.einsum('b,kbv->kv', f, dia) + para[:,0]) * unit_ppm

    def density_response(self, mo1):
        '''dD/dB for the first-order orbitals mo1 of one field direction.'''
        c = self._scf.mo_coeff
        d = reduce(numpy.dot, (c, mo1, c[:,self._occ].conj().T))
        return d + d.conj().T


class PNMR(lib.StreamObject):
    '''g tensor, hyperfine tensors and shieldings of an open-shell molecule
    from three Kramers-unrestricted DHF determinants.

    Attributes after kernel():
        mfs           three determinants with orthogonal magnetisations
        reference_axes  the directions asked for (rows)
        directions    directions of their effective spins
        spin_tensor   [k, u]: <Sigma_k> of the state with effective spin along u
        g             g[b, u]: field direction b, effective-spin direction u
        hfc_reduced   [K, u, v]: hyperfine tensor of nucleus K without
                      alpha^2 and the nuclear g factor (spin u, moment v)
        hfc           the same in MHz
        sigma_orb     [K, b, v] in ppm (field b, moment v), as in nmr.DHF
        sigma_curie   [K, b, v] in ppm at the temperature
        fields        fields[i]: field direction used with determinant i
        mo1, info     first-order orbitals of determinant i for fields[i], diagnostics
        tilted        result of tilted_direction_check, if asked for

    Set check_tilted = True to run tilted_direction_check at the end of
    kernel(): a measure of the accuracy for about a third more time.
    '''

    def __init__(self, mol, temperature=298.15):
        self.mol = mol
        self.verbose = mol.verbose
        self.stdout = mol.stdout
        self.temperature = temperature
        self.mb = 'RMB'
        self.gauge_orig = None       # None: London orbitals
        self.conv_tol = 1e-10
        self.max_cycle_cphf = 200
        self.scf_conv_tol = 1e-12
        self.scf_conv_tol_grad = 1e-8
        self.uhf = None              # optional converged UHF used as the start
        self.axes = 'principal'      # magnetisation directions of the determinants
        self.check_tilted = False    # measure the error with a fourth determinant
        self.mfs = None
        self._keys = set(self.__dict__.keys())

    def _start(self):
        return scf.UHF(self.mol).run(conv_tol=1e-11, verbose=0)

    def _reference(self, direction, uhf):
        return reference(self.mol, direction, uhf, self.scf_conv_tol,
                         self.scf_conv_tol_grad)

    def _magnetisation(self, mf):
        return magnetisation(mf)

    def _references_along(self, axes, uhf):
        mfs = [self._reference(u, uhf) for u in axes]
        sigma = numpy.array([self._magnetisation(mf) for mf in mfs])
        dirs = sigma / numpy.linalg.norm(sigma, axis=1)[:,None]
        for k in range(3):
            if dirs[k].dot(axes[k]) < .99:
                raise RuntimeError('Determinant %d is magnetised along %s, not %s'
                                   % (k, dirs[k], axes[k]))
        return mfs, sigma, dirs

    def build_references(self):
        '''Three determinants with orthogonal magnetisations. With
        axes='principal' (default) these are the principal axes of g g^T,
        found from a first set along x, y, z: the results then do not depend
        on the orientation of the molecule. axes='lab' keeps x, y, z; a 3x3
        array gives the directions as rows.'''
        if self.mfs is None:
            uhf = self.uhf
            if uhf is None:
                uhf = self._start()
                if not uhf.converged:
                    raise RuntimeError('The unrestricted starting calculation did not converge')
            orig = (0, 0, 0) if self.gauge_orig is None else self.gauge_orig
            if isinstance(self.axes, str):
                if self.axes not in ('principal', 'lab'):
                    raise ValueError("axes must be 'principal', 'lab' or three directions")
                axes = numpy.eye(3)
            else:
                axes = numpy.asarray(self.axes, float)
                axes = axes / numpy.linalg.norm(axes, axis=1)[:,None]
            mfs, sigma, dirs = self._references_along(axes, uhf)
            for it in range(4 if (isinstance(self.axes, str) and
                                  self.axes == 'principal') else 0):
                e1 = unmix(dirs, [self._response(mf).energy_derivative() for mf in mfs]).T
                w, v = numpy.linalg.eigh(e1.dot(e1.T))
                # nearest to the present axes, so that a molecule in its
                # principal axes keeps its determinants
                order = sorted(range(3), key=lambda k: -abs(axes.dot(v[:,k])).max())
                new = numpy.zeros((3, 3))
                for k in order:
                    free = [i for i in range(3) if not new[i].any()]
                    i = max(free, key=lambda i: abs(axes[i].dot(v[:,k])))
                    new[i] = v[:,k] * numpy.sign(axes[i].dot(v[:,k]))
                change = abs(new - axes).max()
                # degenerate principal values leave the axes arbitrary
                gap = min(w[1] - w[0], w[2] - w[1]) / w[2]
                if change < 1e-6 or gap < 1e-9:
                    break
                mfs, sigma, dirs = self._references_along(new, uhf)
                axes = new
            self.mfs, self.reference_axes = mfs, axes
        self._sigma = numpy.array([self._magnetisation(mf) for mf in self.mfs])
        self.directions = self._sigma / numpy.linalg.norm(self._sigma, axis=1)[:,None]
        return self.mfs

    def zero_field(self, directions=None):
        '''g and hyperfine tensors from the zero-field densities.

        directions[i] is the direction of the effective spin of determinant
        i; by default that of its magnetisation <Sigma>. This corrects a
        determinant whose magnetisation drifted from its axis during the SCF
        iterations (the energy does not depend on the direction). In a
        molecule without symmetry <Sigma> is parallel to the effective spin
        only up to terms of second order in the fine-structure constant.'''
        mol = self.mol
        s = effective_spin(mol)
        self.build_references()
        if directions is not None:
            self.directions = numpy.asarray(directions)
        orig = (0, 0, 0) if self.gauge_orig is None else self.gauge_orig
        # mu_B = 1/2: E1 = 1/2 B g S
        self._e1 = numpy.array([self._response(mf).energy_derivative() for mf in self.mfs])
        self.g = unmix(self.directions, self._e1).T * (2 / s)
        # <Sigma>[k] = sum_u spin_tensor[k, u] e_u for the effective spin along e
        self.spin_tensor = unmix(self.directions, self._sigma).T
        return self.g, self._hyperfine()

    def _hyperfine(self):
        mol = self.mol
        s = effective_spin(mol)
        a1 = [[hyperfine_expectation(mf, k) for k in range(mol.natm)] for mf in self.mfs]
        self.hfc_reduced = unmix(self.directions, a1).transpose(1, 0, 2) / s
        self.hfc = self.hfc_reduced * self._hfc_unit()[:,None,None]
        return self.hfc

    def _hfc_unit(self):
        '''hfc / hfc_reduced of each nucleus.'''
        mol = self.mol
        au2mhz = nist.HARTREE2J / nist.PLANCK * 1e-6
        nuc_mag = .5 * nist.E_MASS / nist.PROTON_MASS
        fac = numpy.array([get_nuc_g_factor(mol.atom_symbol(k)) for k in range(mol.natm)])
        return fac * nuc_mag * nist.ALPHA**2 * au2mhz

    def zero_field_splitting(self):
        '''Estimate of the zero-field splitting from the energies of the
        three determinants, for S >= 1 (None for a doublet): the diagonal
        of the traceless tensor D of the effective-spin Hamiltonian S.D.S
        in the reference axes (rows of reference_axes), in hartree,

            E_u - mean(E) = S (S - 1/2) D_uu .

        Only the part that the Hamiltonian has: Dirac-Coulomb gives the
        spin-orbit part, and the spin-spin part, which dominates in light
        molecules, needs the Breit or Gaunt term. The thermal average of
        the shielding neglects D and holds for |D| << kT.'''
        s = effective_spin(self.mol)
        if s < 1:
            return None
        self.build_references()
        e = numpy.array([mf.e_tot for mf in self.mfs])
        return (e - e.mean()) / (s * (s - .5))

    def response(self, b):
        return self._response(self.mfs[b])

    def _response(self, mf):
        obj = _Response(mf)
        obj.mb = self.mb
        obj.gauge_orig = self.gauge_orig
        obj.verbose = logger.QUIET
        return obj

    def kernel(self):
        mol = self.mol
        log = logger.new_logger(self, self.verbose)
        s = effective_spin(mol)
        self.zero_field()
        self.mo1, self.info, fields, cols = [], [], [], []
        objs = [self.response(i) for i in range(3)]
        results = torque_free_responses(objs, self.conv_tol, self.max_cycle_cphf)
        for i, (obj, (f, mo1, info)) in enumerate(zip(objs, results)):
            cols.append(obj.shielding(f, mo1))
            fields.append(f)
            self.mo1.append(mo1)
            self.info.append(info)
            log.debug('reference %d: field %s soft modes %s residual %.1e', i, f,
                      info['soft_mode_energies'], info['relative_residual'])
        # fields[i] is the field direction used with determinant i; the
        # response is linear in the field
        self.fields = numpy.array(fields)
        self.sigma_orb = unmix(self.fields, cols).transpose(1, 0, 2)
        kt = KB_HARTREE * self.temperature
        self.zfs = self.zero_field_splitting()
        if self.zfs is not None:
            spread = numpy.ptp([mf.e_tot for mf in self.mfs])
            log.info('zero-field splitting (estimate, diagonal of D in the reference axes, '
                     'hartree): %s', self.zfs)
            if spread > .1 * kt:
                log.warn('The energies of the three determinants differ by %.1e hartree, '
                         'kT is %.1e: the zero-field splitting is not small, and the Curie '
                         'term S(S+1)/(3kT) is not valid at this temperature', spread, kt)
        self.sigma_curie = (-s * (s + 1) / (6 * kt) * nist.ALPHA**2 * 1e6
                            * numpy.einsum('bu,kuv->kbv', self.g, self.hfc_reduced))
        self.sigma = self.sigma_orb + self.sigma_curie
        w = max(abs(numpy.array(info['soft_mode_energies'])).max() for info in self.info)
        if w > SOFT_MODE_WARN:
            log.warn('Rotating the spin changes the energy of a determinant by up to %.1e '
                     'hartree (Hessian value), a sign of strong spin-orbit coupling. In tests '
                     'with such values (BiH2, PoH2+) the error was 1 to 2 %% of the largest '
                     'element of sigma_orb for the heavy atom and up to about 10 ppm for its '
                     'hydrogen atoms. Set check_tilted = True to measure it.', w)
        if self.verbose >= logger.NOTE:
            log.note('g tensor [field, spin]\n%s', self.g)
            for k in range(mol.natm):
                log.note('atom %d %s: A_iso %.4f MHz, sigma_orb %.4f, Curie %.4f, total %.4f ppm (%.2f K)',
                         k, mol.atom_symbol(k), numpy.trace(self.hfc[k]) / 3,
                         numpy.trace(self.sigma_orb[k]) / 3, numpy.trace(self.sigma_curie[k]) / 3,
                         numpy.trace(self.sigma[k]) / 3, self.temperature)
        if self.check_tilted:
            self.tilted_direction_check()
        return self.sigma

    def tilted_direction_check(self, direction=(1, 1, 1)):
        '''How well do the three determinants describe other directions of the
        spin? One more determinant is converged with the magnetisation along
        direction (in the axes of reference_axes). For an exact effective
        spin its energy derivative, hyperfine fields and orbital shielding
        follow linearly from g, hfc and sigma_orb. The differences come from
        higher orders of the spin-orbit coupling and estimate the error of
        these tensors. Call it after kernel().

        Returns a dictionary (also self.tilted) with the largest differences:
            direction    direction of the effective spin
            spin_length  length of the effective spin, 1 without error
            g            in units of g
            hfc          for each atom, in MHz
            sigma_orb    for each atom, in ppm
            *_relative   relative to the largest element of the tensor
        '''
        if getattr(self, 'sigma_orb', None) is None:
            raise RuntimeError('Run kernel() first')
        log = logger.new_logger(self, self.verbose)
        mol = self.mol
        s = effective_spin(mol)
        u = numpy.asarray(direction, float).dot(self.reference_axes)
        mf = self._reference(u / numpy.linalg.norm(u),
                             self._start() if self.uhf is None else self.uhf)
        e = numpy.linalg.solve(self.spin_tensor, self._magnetisation(mf))
        length = numpy.linalg.norm(e)
        e = e / length
        obj = self._response(mf)
        dg = obj.energy_derivative() * (2 / s) - self.g.dot(e)
        a = numpy.array([hyperfine_expectation(mf, k) for k in range(mol.natm)]) / s
        da = a - numpy.einsum('u,kuv->kv', e, self.hfc_reduced)
        (f, mo1, info), = torque_free_responses([obj], self.conv_tol, self.max_cycle_cphf)
        ds = obj.shielding(f, mo1) - numpy.einsum('b,kbv->kv', f, self.sigma_orb)
        r = {'direction': e, 'spin_length': length, 'g': abs(dg).max(),
             'hfc': abs(da * self._hfc_unit()[:,None]).max(axis=1),
             'sigma_orb': abs(ds).max(axis=1)}
        r['g_relative'] = r['g'] / abs(self.g).max()
        r['hfc_relative'] = abs(da).max(axis=1) / abs(self.hfc_reduced).max(axis=(1, 2))
        r['sigma_orb_relative'] = r['sigma_orb'] / abs(self.sigma_orb).max(axis=(1, 2))
        self.tilted = r
        log.note('Spin along a tilted direction, largest difference from the three determinants '
                 '(%% of the largest element): g %.1e (%.2g %%)', r['g'], r['g_relative'] * 100)
        for k in range(mol.natm):
            log.note('atom %d %s: A %.1e MHz (%.2g %%), sigma_orb %.1e ppm (%.2g %%)',
                     k, mol.atom_symbol(k), r['hfc'][k], r['hfc_relative'][k] * 100,
                     r['sigma_orb'][k], r['sigma_orb_relative'][k] * 100)
        return r

    def density_response(self):
        '''dD/dB_x,y,z in the four-component AO basis, combined linearly from
        the responses of the three determinants, and the weights
        w[b, i] = (F^-1)[b, i] with which determinant i enters column b.'''
        winv = numpy.linalg.inv(self.fields)
        d = [self.response(i)._with_setup().density_response(self.mo1[i]) for i in range(3)]
        return numpy.tensordot(winv, numpy.array(d), axes=1), winv
