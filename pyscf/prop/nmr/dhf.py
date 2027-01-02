#!/usr/bin/env python
# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

'''
Dirac-Hartree-Fock NMR shielding (Dirac-Coulomb with full SS integrals).

The default is restricted magnetic balance with London orbitals. Use
mb='RKB' for restricted kinetic balance or gauge_orig=(x, y, z) for a
common origin in bohr. Reduced MO spaces must retain equal numbers of
electronic and negative-energy states. This check cannot establish that
a truncated AO basis preserves kinetic balance.
'''

from functools import reduce
import numpy
from pyscf import lib, scf
from pyscf.lib import logger
from pyscf.scf import _vhf
from pyscf.prop.nmr import rhf as rhf_nmr
from pyscf.data import nist


def _balance(mb):
    if not isinstance(mb, str) or mb.upper() not in ('RKB', 'RMB'):
        raise ValueError("Magnetic balance must be 'RKB' or 'RMB'")
    return mb.upper()


def _check_gaunt(with_gaunt):
    if with_gaunt:
        raise NotImplementedError('Gaunt NMR response is not implemented')


def _check_hamiltonian(mf):
    if not isinstance(mf, scf.dhf.DHF):
        raise TypeError('Four-component NMR requires a DHF reference')
    _check_gaunt(mf.with_gaunt)
    if mf.with_breit:
        raise NotImplementedError('Breit NMR response is not implemented')
    # Both the London and RMB derivative builds include (SS|SS) terms.
    if not mf.with_ssss:
        raise NotImplementedError('DHF shielding requires full (SS|SS) integrals')


def _check_method(mf):
    if isinstance(mf, scf.hf.KohnShamDFT):
        raise NotImplementedError('nmr.DHF does not support DKS references. '
                                  'Use nmr.DKS (pyscf.prop.nmr.dks).')
    _check_hamiltonian(mf)


def _check_closed_shell(mf):
    # The response of an open-shell determinant to a field perpendicular to
    # its magnetisation diverges (spin rotation costs no energy).
    mol = mf.mol
    if mol.spin != 0 or mol.nelectron % 2:
        raise NotImplementedError('nmr.DHF and nmr.DKS are for closed shells. '
                                  'Open shells: pyscf.prop.nmr.dhf_ku.PNMR.')


# Largest relative norm of the time-odd part of the density matrix that a
# closed-shell reference may have. Converged closed shells give 1e-11;
# broken-symmetry determinants of a singlet molecule give about 1.
TIME_REVERSAL_TOL = 1e-6


def time_reversal_defect(mf, dm=None):
    """||S^1/2 (D - T D T^-1) S^1/2|| / ||S^1/2 D S^1/2|| (Frobenius norms)
    of the four-component density matrix: zero for a Kramers-restricted
    closed shell, whatever unitary mixes the occupied spinors."""
    if dm is None:
        dm = mf.make_rdm1()
    s = mf.get_ovlp()
    odd = dm - scf.dhf.time_reversal_matrix(mf.mol, dm)
    num = numpy.einsum('ij,ji->', s @ odd, s @ odd.conj().T).real
    den = numpy.einsum('ij,ji->', s @ dm, s @ dm.conj().T).real
    return numpy.sqrt(max(num, 0.) / den)


def _check_time_reversal(nmrobj, mf):
    """The closed-shell response equations assume a time-reversal symmetric
    reference: no spin density, no current, no first-order charge density.
    spin = 0 and an even number of electrons do not guarantee it: a
    broken-symmetry determinant (stretched bonds, a magnetised start) passes
    both, and its response to a field perpendicular to the magnetisation is
    meaningless (thousands of ppm for H2 at 4 bohr)."""
    if mf.mo_coeff is None or mf.mo_occ is None:
        return
    key = (id(mf.mo_coeff), id(mf.mo_occ))
    cached = getattr(nmrobj, '_time_reversal_checked', None)
    if cached is None or cached[0] != key:
        cached = (key, time_reversal_defect(mf))
        nmrobj._time_reversal_checked = cached
    if not cached[1] <= TIME_REVERSAL_TOL:
        raise RuntimeError(
            'The reference is not time-reversal symmetric (relative time-odd '
            'part of the density matrix %.1e, limit %.0e). nmr.DHF and nmr.DKS '
            'are for closed shells; a broken-symmetry or open-shell determinant '
            'needs pyscf.prop.nmr.dhf_ku.' % (cached[1], TIME_REVERSAL_TOL))


def _check_scf_tolerance(nmrobj, mf):
    # Shieldings are linear in the orbital error. With PySCF's default DHF
    # thresholds (conv_tol=1e-9, gradient ~3e-5) tensor elements of bent
    # molecules moved by up to ~2 ppm against conv_tol_grad=1e-7.
    grad = mf.conv_tol_grad
    if grad is None:
        grad = numpy.sqrt(mf.conv_tol)
    if grad > 1e-6:
        logger.warn(nmrobj, 'DHF reference converged only to gradient %.1e. '
                    'Use conv_tol=1e-12, conv_tol_grad=1e-7 or tighter for '
                    'shieldings converged to ~0.01 ppm.', grad)


def _spinor_masks(mol, mo_coeff, mo_occ, mo_energy):
    """Separate the AO large/small split from the MO energy partition."""
    if mo_coeff is None or mo_occ is None:
        raise ValueError('Missing DHF reference orbitals or occupations')
    nao, nmo = mo_coeff.shape
    if nao != 2 * mol.nao_2c() or nmo > nao or mo_occ.shape != (nmo,):
        raise ValueError('Inconsistent four-component AO/MO dimensions')
    if not numpy.all((mo_occ == 0) | (mo_occ == 1)):
        raise ValueError('DHF shielding requires integer spinor occupations')
    occ = mo_occ > 0
    if occ.sum() != mol.nelectron:
        raise ValueError('DHF occupation count does not match the molecule')
    if mo_energy is None:
        # Legacy module-level para() assumes a complete, energy-ordered basis.
        if nmo != nao:
            raise ValueError('Rectangular MO coefficients require mo_energy')
        neg = numpy.arange(nmo) < nmo // 2
    else:
        if mo_energy.shape != (nmo,) or not numpy.isfinite(mo_energy).all():
            raise ValueError('Invalid DHF orbital energies')
        # PySCF subtracts the rest energy. A bound electronic spinor can
        # have a negative eigenvalue, so zero is not the branch separator.
        boundary = -lib.param.LIGHT_SPEED**2
        neg = mo_energy < boundary
        if 2 * neg.sum() != nmo or numpy.any(mo_energy == boundary):
            raise ValueError('Unbalanced positive/negative DHF spectrum. '
                             'Check overlap truncation and SCF occupations.')
    if numpy.any(neg & occ):
        raise ValueError('Occupied negative-energy DHF spinor')
    return neg, occ, ~(neg | occ)


def dia(mol, dm0, gauge_orig=None, shielding_nuc=None, mb='RMB'):
    mb = _balance(mb)
    if shielding_nuc is None:
        shielding_nuc = range(mol.natm)
    n4c = dm0.shape[0]
    n2c = n4c // 2
    msc_dia = []
    for atm_id in shielding_nuc:
        with mol.with_rinv_origin(mol.atom_coord(atm_id)):
            if gauge_orig is None:
                t11 = mol.intor('int1e_spgsa01_spinor', 9)
                if mb == 'RMB':
                    t11 += mol.intor('int1e_giao_sa10sa01_spinor', 9)
            elif mb == 'RMB':
                with mol.with_common_origin(gauge_orig):
                    t11 = mol.intor('int1e_cg_sa10sa01_spinor', 9)
            else:
                t11 = numpy.zeros(9)
        h11 = numpy.zeros((9, n4c, n4c), complex)
        for i in range(9):
            h11[i,n2c:,:n2c] = t11[i] * .5
            h11[i,:n2c,n2c:] = t11[i].conj().T * .5
        a11 = numpy.real(numpy.einsum('xij,ji->x', h11, dm0))
        #    XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ = 1..9
        #  => [[XX, XY, XZ], [YX, YY, YZ], [ZX, ZY, ZZ]]
        msc_dia.append(a11)
    return numpy.array(msc_dia).reshape(-1, 3, 3)

def para(mol, mo10, mo_coeff, mo_occ, shielding_nuc=None, mo_energy=None):
    """Contract the response, optionally using the supplied MO energy ordering.

    Supply mo_energy for reduced or reordered spinor spaces. Without it the
    original full, negative-energy-first convention applies.
    """
    if shielding_nuc is None:
        shielding_nuc = range(mol.natm)
    neg, occ, pos = _spinor_masks(mol, mo_coeff, mo_occ, mo_energy)
    n4c, nmo = mo_coeff.shape
    n2c = mol.nao_2c()
    if numpy.shape(mo10) != (3, nmo, occ.sum()):
        raise ValueError('Expected DHF response with shape (3, nmo, nocc)')
    msc_para = numpy.zeros((len(shielding_nuc),3,3))
    para_pos = numpy.zeros_like(msc_para)
    para_neg = numpy.zeros_like(msc_para)
    para_occ = numpy.zeros_like(msc_para)
    h01 = numpy.zeros((3, n4c, n4c), complex)
    orbo = mo_coeff[:,occ]
    for n, atm_id in enumerate(shielding_nuc):
        with mol.with_rinv_origin(mol.atom_coord(atm_id)):
            t01 = mol.intor('int1e_sa01sp_spinor', 3)
        for m in range(3):
            h01[m,:n2c,n2c:] = .5 * t01[m]
            h01[m,n2c:,:n2c] = .5 * t01[m].conj().T
        h01_mo = [reduce(numpy.dot, (mo_coeff.conj().T, x, orbo)) for x in h01]
        for b in range(3):
            for m in range(3):
                # + c.c.
                p = numpy.einsum('ij,ij->i', mo10[b].conj(), h01_mo[m]).real * 2
                msc_para[n,b,m] = p.sum()
                para_neg[n,b,m] = p[neg].sum()
                para_occ[n,b,m] = p[occ].sum()
                para_pos[n,b,m] = p[pos].sum()
    return msc_para, para_pos, para_neg, para_occ

def _scaled_exchange(vhf1, mol, vk, hyb, lr_exchange):
    '''hyb * vk plus, for range-separated hybrids, lr_exchange = (factor,
    omega): factor times the exchange of the long-range operator
    erf(omega r12)/r12, from the same routine vhf1(mol).'''
    vk = hyb * vk
    if lr_exchange is not None and abs(lr_exchange[0]) > 1e-10:
        factor, omega = lr_exchange
        with mol.with_range_coulomb(omega):
            vk += factor * vhf1(mol)[1]
    return vk

def make_h10giao(mol, dm0, with_gaunt=False, verbose=logger.WARN, hyb=1,
                 lr_exchange=None):
    # hyb scales the exchange part (Dirac-Kohn-Sham hybrids); lr_exchange
    # adds long-range exchange, see _scaled_exchange
    _check_gaunt(with_gaunt)
    if isinstance(verbose, logger.Logger):
        log = verbose
    else:
        log = logger.Logger(mol.stdout, verbose)
    log.debug('first order Fock matrix / GIAOs')
    n4c = dm0.shape[0]
    n2c = n4c // 2
    c = lib.param.LIGHT_SPEED

    tg = mol.intor('int1e_spgsp_spinor', 3)
    vg = mol.intor('int1e_gnuc_spinor', 3)
    wg = mol.intor('int1e_spgnucsp_spinor', 3)

    vj, vk = _call_giao_vhf1(mol, dm0)
    h1 = vj - _scaled_exchange(lambda m: _call_giao_vhf1(m, dm0), mol, vk,
                               hyb, lr_exchange)

    for i in range(3):
        h1[i,:n2c,:n2c] += vg[i]
        h1[i,n2c:,:n2c] += tg[i] * .5
        h1[i,:n2c,n2c:] += tg[i].conj().T * .5
        h1[i,n2c:,n2c:] += wg[i]*(.25/c**2) - tg[i]*.5
    return h1

def make_h10rkb(mol, dm0, gauge_orig=None, with_gaunt=False,
                verbose=logger.WARN):
    _check_gaunt(with_gaunt)
    if isinstance(verbose, logger.Logger):
        log = verbose
    else:
        log = logger.Logger(mol.stdout, verbose)
    log.debug('first order Fock matrix / RKB')
    if gauge_orig is None:
        t1 = mol.intor('int1e_giao_sa10sp_spinor', 3)
    else:
        with mol.with_common_origin(gauge_orig):
            t1 = mol.intor('int1e_cg_sa10sp_spinor', 3)
    n2c = t1.shape[2]
    n4c = n2c * 2
    h1 = numpy.zeros((3, n4c, n4c), complex)
    for i in range(3):
        h1[i,:n2c,n2c:] += .5 * t1[i]
        h1[i,n2c:,:n2c] += .5 * t1[i].conj().T
    return h1

def make_h10rmb(mol, dm0, gauge_orig=None, with_gaunt=False,
                verbose=logger.WARN, hyb=1, lr_exchange=None):
    _check_gaunt(with_gaunt)
    if isinstance(verbose, logger.Logger):
        log = verbose
    else:
        log = logger.Logger(mol.stdout, verbose)
    log.debug('first order Fock matrix / RMB')
    n4c = dm0.shape[0]
    n2c = n4c // 2
    c = lib.param.LIGHT_SPEED
    if gauge_orig is None:
        t1 = mol.intor('int1e_giao_sa10sp_spinor', 3)
        v1 = mol.intor('int1e_giao_sa10nucsp_spinor', 3)
        vj, vk = _call_rmb_vhf1(mol, dm0, 'giao')
        vk = _scaled_exchange(lambda m: _call_rmb_vhf1(m, dm0, 'giao'), mol,
                              vk, hyb, lr_exchange)
    else:
        with mol.with_common_origin(gauge_orig):
            t1 = mol.intor('int1e_cg_sa10sp_spinor', 3)
            v1 = mol.intor('int1e_cg_sa10nucsp_spinor', 3)
            vj, vk = _call_rmb_vhf1(mol, dm0, 'cg')
            vk = _scaled_exchange(lambda m: _call_rmb_vhf1(m, dm0, 'cg'),
                                  mol, vk, hyb, lr_exchange)
    h1 = vj - vk

    for i in range(3):
        t1cc = t1[i] + t1[i].conj().T
        h1[i,:n2c,n2c:] += t1cc * .5
        h1[i,n2c:,:n2c] += t1cc * .5
        h1[i,n2c:,n2c:] +=-t1cc * .5 + (v1[i]+v1[i].conj().T) * (.25/c**2)
    return h1

def make_h10(mol, dm0, gauge_orig=None, mb='RMB', with_gaunt=False,
             verbose=logger.WARN):
    if _balance(mb) == 'RMB':
        h1 = make_h10rmb(mol, dm0, gauge_orig, with_gaunt, verbose)
    else: # RKB
        h1 = make_h10rkb(mol, dm0, gauge_orig, with_gaunt, verbose)
    if gauge_orig is None:
        h1 += make_h10giao(mol, dm0, with_gaunt, verbose)
    return h1

def get_fock(nmrobj, dm0=None, gauge_orig=None):
    """First order Fock matrix wrt external magnetic field."""
    nmrobj._check_method(nmrobj._scf)
    if dm0 is None: dm0 = nmrobj._scf.make_rdm1()
    if gauge_orig is None: gauge_orig = nmrobj.gauge_orig
    t0 = (logger.process_clock(), logger.perf_counter())
    log = logger.Logger(nmrobj.stdout, nmrobj.verbose)
    mol = nmrobj.mol
    if _balance(nmrobj.mb) == 'RMB':
        h1 = make_h10rmb(mol, dm0, gauge_orig,
                         with_gaunt=nmrobj._scf.with_gaunt, verbose=log)
    else: # RKB
        h1 = make_h10rkb(mol, dm0, gauge_orig,
                         with_gaunt=nmrobj._scf.with_gaunt, verbose=log)
    t0 = log.timer('%s h1'%nmrobj.mb, *t0)
    if nmrobj.chkfile:
        lib.chkfile.dump(nmrobj.chkfile, 'nmr/h1', h1)

    if gauge_orig is None:
        h1 += make_h10giao(mol, dm0,
                           with_gaunt=nmrobj._scf.with_gaunt, verbose=log)
    t0 = log.timer('GIAO', *t0)
    if nmrobj.chkfile:
        lib.chkfile.dump(nmrobj.chkfile, 'nmr/h1giao', h1)
    return h1

def make_s10(mol, gauge_orig=None, mb='RMB'):
    """First order overlap matrix wrt external magnetic field."""
    n2c = mol.nao_2c()
    n4c = n2c * 2
    c = lib.param.LIGHT_SPEED
    s1 = numpy.zeros((3, n4c, n4c), complex)
    if _balance(mb) == 'RMB':
        if gauge_orig is None:
            t1 = mol.intor('int1e_giao_sa10sp_spinor', 3)
        else:
            with mol.with_common_origin(gauge_orig):
                t1 = mol.intor('int1e_cg_sa10sp_spinor', 3)
        for i in range(3):
            t1cc = t1[i] + t1[i].conj().T
            s1[i,n2c:,n2c:] = t1cc * (.25/c**2)

    if gauge_orig is None:
        sg = mol.intor('int1e_govlp_spinor', 3)
        tg = mol.intor('int1e_spgsp_spinor', 3)
        s1[:,:n2c,:n2c] += sg
        s1[:,n2c:,n2c:] += tg * (.25/c**2)
    return s1
get_ovlp = make_s10

def gen_vind(mf, mo_coeff, mo_occ):
    '''Induced potential'''
    _check_method(mf)
    mol = mf.mol
    occidx = mo_occ > 0
    orbo = mo_coeff[:,occidx]
    nao, nmo = mo_coeff.shape
    nocc = orbo.shape[1]
    def vind(mo1):
        #direct_scf_bak, mf.direct_scf = mf.direct_scf, False
        dm1 = numpy.asarray([reduce(numpy.dot, (mo_coeff, x, orbo.T.conj()))
                             for x in mo1.reshape(-1,nmo,nocc)])
        dm1 = dm1 + dm1.transpose(0,2,1).conj()
# hermi=1 because dm1 = C^1 C^{0dagger} + C^0 C^{1dagger}
        v1mo = numpy.asarray([reduce(numpy.dot, (mo_coeff.T.conj(), x, orbo))
                              for x in mf.get_veff(mol, dm1, hermi=1)])
        #mf.direct_scf = direct_scf_bak
        return v1mo.ravel()
    return vind

def _gmres_lockstep(matvec, b, tol=1e-9, restart=100, max_restarts=50, x0=None):
    """Restarted GMRES for several independent right-hand sides in lockstep.

    matvec(x, idx) applies the real linear operator to the rows of x, which
    belong to the right-hand sides idx. Every right-hand side has its own
    Krylov space, as if the systems were solved one after the other, but each
    step is one call of matvec for all systems that are not converged yet.
    Returns the solutions and a flag per system (0: converged to the relative
    residual tol according to GMRES, 1: not converged, -1: matvec returned
    numbers that are not finite). Without x0 the caller checks the true
    residuals. With x0 the iterations start from there, and a system only
    counts as converged when its recomputed residual b - A x is below tol.
    """
    b = numpy.asarray(b)
    nset, n = b.shape
    restart = min(restart, n)
    x = numpy.zeros_like(b) if x0 is None else numpy.array(x0)
    bnorm = numpy.linalg.norm(b, axis=1)
    info = numpy.ones(nset, dtype=int)
    info[bnorm == 0] = 0
    r = b.copy()
    for cycle in range(max_restarts):
        active = [k for k in range(nset) if info[k] > 0]
        if not active:
            break
        if cycle > 0 or x0 is not None:
            r[active] = b[active] - matvec(x[active], active)
        beta = numpy.linalg.norm(r, axis=1)
        for k in active:
            if beta[k] <= tol * bnorm[k]:
                info[k] = 0
        active = [k for k in active if info[k] > 0]
        basis = dict((k, [r[k] / beta[k]]) for k in active)
        hess = dict((k, numpy.zeros((restart+1, restart))) for k in active)
        running = list(active)
        for j in range(restart):
            if not running:
                break
            w = matvec(numpy.array([basis[k][j] for k in running]), running)
            still = []
            for k, v in zip(running, w):
                q = numpy.array(basis[k])
                vnorm = numpy.linalg.norm(v)
                for _ in range(2):  # Gram-Schmidt, twice
                    c = q @ v
                    v = v - c @ q
                    hess[k][:j+1,j] += c
                h = numpy.linalg.norm(v)
                hess[k][j+1,j] = h
                e1 = numpy.zeros(j + 2)
                e1[0] = beta[k]
                hk = hess[k][:j+2,:j+1]
                if not numpy.isfinite(hk).all():
                    x[k] = numpy.nan
                    info[k] = -1
                    continue
                y = numpy.linalg.lstsq(hk, e1, rcond=None)[0]
                res = numpy.linalg.norm(hk @ y - e1)
                done = res <= tol * bnorm[k]
                if done or j + 1 == restart or h <= 1e-14 * vnorm:
                    x[k] += y @ q
                    if done and x0 is None:
                        info[k] = 0
                else:
                    basis[k].append(v / h)
                    still.append(k)
            running = still
    return x, info


#TODO: merge to hessian.rhf.solve_mo1 function
def _solve_withs1_real(fvind, mo_energy, mo_occ, h1, s1, max_cycle=50,
                       tol=1e-9, verbose=logger.WARN):
    """First-order DHF orbitals for a field-dependent basis.

    Same equations as pyscf.scf.cphf.solve_withs1, but the induced potential
    of DHF is only R-linear: the first-order density contains
    C^1 C^0+ + C^0 C^1+, so fvind(1j*x) != 1j*fvind(x). A complex Krylov
    solver then stalls (residual ~1e-2 for non-linear molecules). The real
    and imaginary parts of the vir-occ block are therefore solved as
    independent real unknowns, with restarted GMRES.
    """
    log = logger.new_logger(verbose=verbose)
    occidx = mo_occ > 0
    viridx = ~occidx
    e_i = mo_energy[occidx]
    e_a = mo_energy[viridx]
    e_ai = 1 / (e_a[:,None] - e_i)
    nocc = e_i.size
    nmo = mo_energy.size
    nvir = nmo - nocc
    nset = h1.shape[0]
    s1 = s1.reshape(nset, nmo, nocc)
    hs = h1.reshape(nset, nmo, nocc) - s1 * e_i

    base = numpy.empty((nset, nmo, nocc), dtype=numpy.result_type(hs, 1j))
    base[:,viridx] = -hs[:,viridx] * e_ai
    base[:,occidx] = -.5 * s1[:,occidx]
    occ_part = base.copy()
    occ_part[:,viridx] = 0
    # The fixed occupied block enters the vir-occ equations through fvind.
    rhs = base[:,viridx] - fvind(occ_part).reshape(nset,nmo,nocc)[:,viridx] * e_ai

    def unpack(x):
        x = x.reshape(-1, 2, nvir, nocc)
        mo1 = numpy.zeros((x.shape[0], nmo, nocc), dtype=base.dtype)
        mo1[:,viridx] = x[:,0] + 1j * x[:,1]
        return mo1

    def pack(v):
        v = v.reshape(-1, nvir, nocc)
        return numpy.stack((v.real, v.imag), axis=1).reshape(v.shape[0], -1)

    def vind_vo(x):
        v = fvind(unpack(x)).reshape(-1, nmo, nocc)[:,viridx] * e_ai
        return pack(v)

    b = pack(rhs)
    # pyscf.lib.krylov can report subspace convergence while the true
    # residual of this non-symmetric system stays at 1e-5..1e-2. Use
    # restarted GMRES and check the true residual. All right-hand sides
    # (field directions) advance together: one call of fvind per step.
    op = lambda v, idx=None: v + vind_vo(v)
    x, info = _gmres_lockstep(op, b, tol, 100, max(max_cycle, 1))

    bnorm = numpy.linalg.norm(b, axis=1)
    bnorm[bnorm == 0] = 1
    thresh = max(tol, 1e-12) * 10

    def finish(k):
        # Orbitals and first-order Fock matrix. fvind is R-linear, so the last
        # potential also gives the true residual x + e_ai fvind(x) - rhs of
        # the vir-occ equations.
        mo1 = unpack(x[k])
        mo1[:,occidx] = base[k][:,occidx]
        f1 = hs[k] + fvind(mo1).reshape(-1, nmo, nocc)
        r = numpy.linalg.norm(pack(mo1[:,viridx] + f1[:,viridx] * e_ai), axis=1)
        return mo1, f1, r / bnorm[k]

    mo1, fock1, resid = finish(slice(None))
    bad = numpy.where(~(resid <= thresh))[0]
    if bad.size:
        # The integral screening depends on the density, so fvind is linear
        # only up to the screening threshold. For a very small solution that
        # error can exceed a tight tol. Iterate on the recomputed residual.
        x[bad], info[bad] = _gmres_lockstep(op, b[bad], tol, 100,
                                            max(max_cycle, 1), x0=x[bad])
        mo1[bad], fock1[bad] = finish(bad)[:2]
        resid[bad] = numpy.linalg.norm(op(x[bad]) - b[bad], axis=1) / bnorm[bad]
    hs = fock1
    for k in range(nset):
        log.debug('DHF CPHF field %d: GMRES info %d, relative residual %g',
                  k, info[k], resid[k])
        # written so that a NaN fails
        if not resid[k] <= thresh:
            raise RuntimeError('DHF CPHF equations not converged for field '
                               'component %d: relative residual %g (GMRES info '
                               '%d). Increase max_cycle_cphf.'
                               % (k, resid[k], info[k]))

    mo1[:,viridx] = hs[:,viridx] / (e_i - e_a[:,None])
    mo_e1 = hs[:,occidx,:] + mo1[:,occidx] * (e_i[:,None] - e_i)
    return mo1, mo_e1


@lib.with_doc(rhf_nmr.solve_mo1.__doc__)
def solve_mo1(nmrobj, mo_energy=None, mo_coeff=None, mo_occ=None,
              h1=None, s1=None, with_cphf=None):
    mf = nmrobj._scf
    nmrobj._check_method(mf)
    _balance(nmrobj.mb)
    if mo_energy is None:
        mo_energy = mf.mo_energy
        if mo_energy is None:
            raise ValueError('Missing DHF orbital energies')
    if mo_coeff is None: mo_coeff = mf.mo_coeff
    if mo_occ is None: mo_occ = mf.mo_occ
    _spinor_masks(mf.mol, mo_coeff, mo_occ, mo_energy)
    if with_cphf is None: with_cphf = nmrobj.cphf
    if not with_cphf:
        return rhf_nmr.solve_mo1(nmrobj, mo_energy, mo_coeff, mo_occ,
                                 h1, s1, False)

    cput1 = (logger.process_clock(), logger.perf_counter())
    log = logger.Logger(nmrobj.stdout, nmrobj.verbose)
    orbo = mo_coeff[:,mo_occ>0]
    if h1 is None:
        dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        h1 = lib.einsum('xpq,pi,qj->xij', nmrobj.get_fock(dm0),
                        mo_coeff.conj(), orbo)
        cput1 = log.timer('first order Fock matrix', *cput1)
    if s1 is None:
        s1 = lib.einsum('xpq,pi,qj->xij', nmrobj.get_ovlp(nmrobj.mol),
                        mo_coeff.conj(), orbo)
    vind = with_cphf if callable(with_cphf) else nmrobj.gen_vind(mf, mo_coeff, mo_occ)
    mo10, mo_e10 = _solve_withs1_real(vind, mo_energy, mo_occ, h1, s1,
                                      nmrobj.max_cycle_cphf, nmrobj.conv_tol,
                                      verbose=log)
    log.timer('solving mo1 eqn', *cput1)
    return mo10, mo_e10


class NMR(rhf_nmr.NMR):
    __doc__ = 'magnetic shielding constants'
    def __init__(self, scf_method):
        rhf_nmr.NMR.__init__(self, scf_method)
        self.cphf = True
        self.mb = 'RMB'
        self._keys = self._keys.union(['mb'])

    def dump_flags(self, verbose=None):
        rhf_nmr.NMR.dump_flags(self, verbose)
        logger.info(self, 'MB basis = %s', self.mb)
        return self

    def _check_method(self, mf):
        _check_method(mf)
        _check_closed_shell(mf)
        _check_time_reversal(self, mf)

    def gen_vind(self, mf, mo_coeff, mo_occ):
        return gen_vind(mf, mo_coeff, mo_occ)

    def shielding(self, mo1=None):
        mf = self._scf
        self._check_method(mf)
        _balance(self.mb)
        if not mf.converged or mf.mo_energy is None:
            raise RuntimeError('DHF shielding requires a converged SCF reference')
        _spinor_masks(self.mol, mf.mo_coeff, mf.mo_occ, mf.mo_energy)
        _check_scf_tolerance(self, mf)
        cput0 = (logger.process_clock(), logger.perf_counter())
        self.dump_flags()
        if self.verbose >= logger.WARN:
            self.check_sanity()

        t0 = (logger.process_clock(), logger.perf_counter())
        unit_ppm = nist.ALPHA**2 * 1e6
        msc_dia = self.dia() * unit_ppm
        t0 = logger.timer(self, 'h11', *t0)
        msc_para, para_pos, para_neg, para_occ = \
                [x*unit_ppm for x in self.para(mo10=mo1)]
        e11 = msc_para + msc_dia
        if not numpy.isfinite(e11).all():
            raise FloatingPointError('Non-finite DHF shielding tensor')

        logger.timer(self, 'NMR shielding', *cput0)
        if self.verbose > logger.QUIET:
            for i, atm_id in enumerate(self.shielding_nuc):
                rhf_nmr._write(self.stdout, e11[i],
                               '\ntotal shielding of atom %d %s'
                               % (atm_id, self.mol.atom_symbol(atm_id)))
                rhf_nmr._write(self.stdout, msc_dia[i], 'dia-magnetism')
                rhf_nmr._write(self.stdout, msc_para[i], 'para-magnetism')
                if self.verbose >= logger.INFO:
                    rhf_nmr._write(self.stdout, para_occ[i], 'occ part of para-magnetism')
                    rhf_nmr._write(self.stdout, para_pos[i], 'vir-pos part of para-magnetism')
                    rhf_nmr._write(self.stdout, para_neg[i], 'vir-neg part of para-magnetism')
        return e11

    def dia(self, mol=None, dm0=None, gauge_orig=None, shielding_nuc=None):
        self._check_method(self._scf)
        if mol is None: mol = self.mol
        if gauge_orig is None: gauge_orig = self.gauge_orig
        if shielding_nuc is None: shielding_nuc = self.shielding_nuc
        if dm0 is None:
            dm0 = self._scf.make_rdm1(self._scf.mo_coeff, self._scf.mo_occ)
        return dia(mol, dm0, gauge_orig, shielding_nuc, self.mb)

    def para(self, mol=None, mo10=None, mo_coeff=None, mo_occ=None,
             shielding_nuc=None, mo_energy=None):
        mf = self._scf
        self._check_method(mf)
        if mol is None: mol = self.mol
        if mo_coeff is None: mo_coeff = mf.mo_coeff
        if mo_occ is None: mo_occ = mf.mo_occ
        if mo_energy is None and mo_coeff is mf.mo_coeff:
            mo_energy = mf.mo_energy
        if shielding_nuc is None: shielding_nuc = self.shielding_nuc
        if mo10 is None:
            if mo_energy is None:
                raise ValueError('Supply mo_energy when solving with custom MO coefficients')
            self.mo10, self.mo_e10 = self.solve_mo1(mo_energy, mo_coeff, mo_occ)
            mo10 = self.mo10
        return para(mol, mo10, mo_coeff, mo_occ, shielding_nuc, mo_energy)

    make_h10 = get_fock = get_fock

    def make_s10(self, mol=None, gauge_orig=None):
        if mol is None: mol = self.mol
        if gauge_orig is None: gauge_orig = self.gauge_orig
        return make_s10(mol, gauge_orig, mb=self.mb)
    get_ovlp = make_s10

    solve_mo1 = solve_mo1

scf.dhf.UHF.NMR = lib.class_as_method(NMR)


def _call_rmb_vhf1(mol, dm, key='giao'):
    if not dm.any():
        return numpy.zeros((2,3)+dm.shape, dtype=numpy.complex128)
    c1 = .5 / lib.param.LIGHT_SPEED
    n2c = dm.shape[0] // 2
    dmll = dm[:n2c,:n2c].copy()
    dmls = dm[:n2c,n2c:].copy()
    dmsl = dm[n2c:,:n2c].copy()
    dmss = dm[n2c:,n2c:].copy()
    vj = numpy.zeros((3,n2c*2,n2c*2), dtype=numpy.complex128)
    vk = numpy.zeros((3,n2c*2,n2c*2), dtype=numpy.complex128)
    vx = _vhf.rdirect_mapdm('int2e_'+key+'_sa10sp1spsp2_spinor', 's2kl',
                            ('ji->s2kl', 'lk->s1ij', 'jk->s1il', 'li->s1kj'),
                            dmss, 3, mol._atm, mol._bas, mol._env) * c1**4
    for i in range(3):
        vx[0,i] = lib.hermi_triu(vx[0,i], 2)
    vj[:,n2c:,n2c:] = vx[0] + vx[1]
    vk[:,n2c:,n2c:] = vx[2] + vx[3]

    vx = _vhf.rdirect_bindm('int2e_'+key+'_sa10sp1_spinor', 's2kl',
                            ('lk->s1ij', 'ji->s2kl', 'jk->s1il', 'li->s1kj'),
                            (dmll,dmss,dmsl,dmls), 3,
                            mol._atm, mol._bas, mol._env) * c1**2
    for i in range(3):
        vx[1,i] = lib.hermi_triu(vx[1,i], 2)
    vj[:,n2c:,n2c:] += vx[0]
    vj[:,:n2c,:n2c] += vx[1]
    vk[:,n2c:,:n2c] += vx[2]
    vk[:,:n2c,n2c:] += vx[3]
    for i in range(3):
        vj[i] = vj[i] + vj[i].T.conj()
        vk[i] = vk[i] + vk[i].T.conj()
    return vj, vk

def _call_giao_vhf1(mol, dm):
    if not dm.any():
        return numpy.zeros((2,3)+dm.shape, dtype=numpy.complex128)
    c1 = .5 / lib.param.LIGHT_SPEED
    n2c = dm.shape[0] // 2
    dmll = dm[:n2c,:n2c].copy()
    dmls = dm[:n2c,n2c:].copy()
    dmsl = dm[n2c:,:n2c].copy()
    dmss = dm[n2c:,n2c:].copy()
    vj = numpy.zeros((3,n2c*2,n2c*2), dtype=numpy.complex128)
    vk = numpy.zeros((3,n2c*2,n2c*2), dtype=numpy.complex128)
    vx = _vhf.rdirect_mapdm('int2e_g1_spinor', 'a4ij',
                            ('lk->s2ij', 'jk->s1il'), dmll, 3,
                            mol._atm, mol._bas, mol._env)
    vj[:,:n2c,:n2c] = vx[0]
    vk[:,:n2c,:n2c] = vx[1]
    vx = _vhf.rdirect_mapdm('int2e_spgsp1spsp2_spinor', 'a4ij',
                            ('lk->s2ij', 'jk->s1il'), dmss, 3,
                            mol._atm, mol._bas, mol._env) * c1**4
    vj[:,n2c:,n2c:] = vx[0]
    vk[:,n2c:,n2c:] = vx[1]
    vx = _vhf.rdirect_bindm('int2e_g1spsp2_spinor', 'a4ij',
                            ('lk->s2ij', 'jk->s1il'), (dmss,dmls), 3,
                            mol._atm, mol._bas, mol._env) * c1**2
    vj[:,:n2c,:n2c] += vx[0]
    vk[:,:n2c,n2c:] += vx[1]
    vx = _vhf.rdirect_bindm('int2e_spgsp1_spinor', 'a4ij',
                            ('lk->s2ij', 'jk->s1il'), (dmll,dmsl), 3,
                            mol._atm, mol._bas, mol._env) * c1**2
    vj[:,n2c:,n2c:] += vx[0]
    vk[:,n2c:,:n2c] += vx[1]
    for i in range(3):
        vj[i] = lib.hermi_triu(vj[i], 1)
        vk[i] = vk[i] + vk[i].T.conj()
    return vj, vk


if __name__ == '__main__':
    from pyscf import gto
    from pyscf import scf
    mol = gto.Mole()
    mol.verbose = 0
    mol.output = None#'out_dhf'

    mol.atom = [['He', (0.,0.,0.)], ]
    mol.basis = {
        'He': [(0, 0, (1., 1.)),
               (0, 0, (3., 1.)),
               (1, 0, (1., 1.)), ]}
    mol.build()

    mf = scf.dhf.UHF(mol)
    mf.scf()
    nmr = mf.NMR()
    nmr.mb = 'RMB'
    nmr.cphf = True
    msc = nmr.shielding()
    print(msc) # 64.4318104
