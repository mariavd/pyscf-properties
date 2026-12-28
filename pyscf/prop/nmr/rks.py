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


from functools import reduce
import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import _vhf
from pyscf.dft import numint
from pyscf.prop.nmr import rhf as rhf_nmr


TAU_GAUGES = ('dobson', 'ms', 'none')

def _check_tau_gauge(tau_gauge):
    if tau_gauge not in TAU_GAUGES:
        raise ValueError("tau_gauge must be 'dobson', 'ms' or 'none'")

def _tau_gauge_of(propobj):
    '''Gauge treatment of tau for the object that calls get_fock or solve_mo1.

    These two functions are shared with other properties (magnetizability,
    nuclear spin-rotation, rotational g tensor, g tensor, ESR), whose classes
    have no attribute tau_gauge.  For LDA, GGA and hybrids the setting is not
    used and None is returned.  For a meta-GGA the attribute is required: a
    property without it has no meta-GGA implementation (its second-order
    terms are missing) and is refused.
    '''
    mf = propobj._scf
    if mf._numint._xc_type(mf.xc) != 'MGGA':
        return None
    if not hasattr(propobj, 'tau_gauge'):
        raise NotImplementedError(
            'meta-GGA functionals are not implemented for %s'
            % propobj.__class__.__name__)
    _check_tau_gauge(propobj.tau_gauge)
    return propobj.tau_gauge

def _check_no_laplacian(vxc):
    if vxc[2] is not None and abs(numpy.asarray(vxc[2])).max() > 0:
        raise NotImplementedError('functionals of the Laplacian of the density')

def get_vxc_giao(ni, mol, grids, xc_code, dms, max_memory=2000, verbose=None,
                 tau_gauge='dobson'):
    xctype = ni._xc_type(xc_code)
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dms, hermi=1)
    ngrids = len(grids.weights)
    BLKSIZE = numint.BLKSIZE
    blksize = int(max_memory*1e6/(12*nao*8*BLKSIZE))
    blksize = max(4, min(blksize, ngrids//BLKSIZE+1, 1200)) * BLKSIZE
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    vmat = numpy.zeros((3,nao,nao))
    if xctype == 'LDA':
        buf = numpy.empty((4,blksize,nao))
        ao_deriv = 0
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory,
                                 blksize=blksize, buf=buf):
            rho = make_rho(0, ao, mask, 'LDA')
            vxc = ni.eval_xc(xc_code, rho, 0, deriv=1)[1]
            vrho = vxc[0]
            aow = numpy.einsum('pi,p->pi', ao, weight*vrho)
            giao = mol.eval_gto('GTOval_ig', coords, comp=3,
                                non0tab=mask, out=buf[1:])
            vmat[0] += numint._dot_ao_ao(mol, aow, giao[0], mask, shls_slice, ao_loc)
            vmat[1] += numint._dot_ao_ao(mol, aow, giao[1], mask, shls_slice, ao_loc)
            vmat[2] += numint._dot_ao_ao(mol, aow, giao[2], mask, shls_slice, ao_loc)
            rho = vxc = vrho = aow = None
    elif xctype == 'GGA':
        buf = numpy.empty((10,blksize,nao))
        ao_deriv = 1
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory,
                                 blksize=blksize, buf=buf):
            rho = make_rho(0, ao, mask, 'GGA')
            vxc = ni.eval_xc(xc_code, rho, 0, deriv=1)[1]
            vrho, vsigma = vxc[:2]
            wv = numpy.empty_like(rho)
            wv[0]  = weight * vrho
            wv[1:] = rho[1:] * (weight * vsigma * 2)

            aow = numpy.einsum('npi,np->pi', ao[:4], wv)
            giao = mol.eval_gto('GTOval_ig', coords, 3, non0tab=mask, out=buf[4:])
            vmat[0] += numint._dot_ao_ao(mol, aow, giao[0], mask, shls_slice, ao_loc)
            vmat[1] += numint._dot_ao_ao(mol, aow, giao[1], mask, shls_slice, ao_loc)
            vmat[2] += numint._dot_ao_ao(mol, aow, giao[2], mask, shls_slice, ao_loc)

            giao = mol.eval_gto('GTOval_ipig', coords, 9, non0tab=mask, out=buf[1:])
            _gga_sum_(vmat, mol, ao, giao, wv, mask, shls_slice, ao_loc)
            rho = vxc = vrho = vsigma = wv = aow = None
    elif xctype == 'MGGA':
        _check_tau_gauge(tau_gauge)
        dm0 = numpy.asarray(dms)
        buf = numpy.empty((9,blksize,nao))
        buf1 = numpy.empty((3,blksize,nao))
        ao_deriv = 1
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory,
                                 blksize=blksize):
            rho = make_rho(0, ao, mask, 'MGGA')
            vxc = ni.eval_xc(xc_code, rho, 0, deriv=1)[1]
            vrho, vsigma, vtau = vxc[0], vxc[1], vxc[3]
            _check_no_laplacian(vxc)
            wv = numpy.empty((4,weight.size))
            wv[0]  = weight * vrho
            wv[1:] = rho[1:4] * (weight * vsigma * 2)

            aow = numpy.einsum('npi,np->pi', ao[:4], wv)
            ig = mol.eval_gto('GTOval_ig', coords, 3, non0tab=mask, out=buf1)
            for b in range(3):
                vmat[b] += numint._dot_ao_ao(mol, aow, ig[b], mask, shls_slice, ao_loc)
            ipig = mol.eval_gto('GTOval_ipig', coords, 9, non0tab=mask, out=buf)
            _gga_sum_(vmat, mol, ao, ipig, wv, mask, shls_slice, ao_loc)

            wt = weight * vtau * .5
            _tau_sum_(vmat, mol, ao, ipig, wt, mask, shls_slice, ao_loc)
            if tau_gauge == 'ms':
                _ms_sum_(vmat, mol, ao, coords, wt, mask, shls_slice, ao_loc)
            elif tau_gauge == 'dobson':
                jcur = _giao_current(ao, ig, ipig, dm0)
                jcur *= _current_kernel(rho[0], vtau) * weight * .5
                _current_sum_(vmat, mol, ao, -jcur, mask, shls_slice, ao_loc)
            rho = vxc = vrho = vsigma = vtau = wv = aow = None

    return vmat - vmat.transpose(0,2,1)

def _tau_sum_(vmat, mol, ao, ipig, wt, mask, shls_slice, ao_loc):
    """vmat[b] += int wt grad(chi_mu).grad(g^b_nu): the London phase in the
    field-free tau; wt = weights * v_tau / 2"""
    for b in range(3):
        for d in range(3):
            aow = numpy.einsum('pi,p->pi', ao[1+d], wt)
            vmat[b] += numint._dot_ao_ao(mol, aow, ipig[3*d+b], mask, shls_slice, ao_loc)

def _ms_sum_(vmat, mol, ao, coords, wt, mask, shls_slice, ao_loc):
    """vmat[b] += int wt chi_mu A^b.grad(chi_nu), A^b = e_b x r / 2: the
    vector potential in tau(pi) = 1/2 sum |(p+A) phi|^2"""
    aow = numpy.einsum('pi,p->pi', ao[0], wt * .5)
    x, y, z = coords.T
    rxd = (y[:,None]*ao[3] - z[:,None]*ao[2],
           z[:,None]*ao[1] - x[:,None]*ao[3],
           x[:,None]*ao[2] - y[:,None]*ao[1])
    for b in range(3):
        vmat[b] += numint._dot_ao_ao(mol, aow, rxd[b], mask, shls_slice, ao_loc)

def _current_kernel(n, vtau):
    """v_tau/n: minus the second derivative of the energy density with respect
    to the current density, from tau - |j|^2/2n"""
    out = numpy.zeros_like(n)
    ok = n > 1e-12
    out[ok] = vtau[ok] / n[ok]
    return out

def _giao_current(ao, ig, ipig, dm0):
    """Current density that the London phases create from the unperturbed
    density matrix, j^b = sum_mn P_mn (g^b_m grad chi_n - chi_m grad g^b_n);
    returns (3 field components, 3 Cartesian components, grids)"""
    c0 = numpy.dot(ao[0], dm0)
    j = numpy.empty((3,3,ao.shape[1]))
    for b in range(3):
        cg = numpy.dot(ig[b], dm0)
        for d in range(3):
            j[b,d] = numpy.einsum('pi,pi->p', cg, ao[1+d])
            j[b,d]-= numpy.einsum('pi,pi->p', c0, ipig[3*d+b])
    return j

def _current_sum_(vmat, mol, ao, a, mask, shls_slice, ao_loc):
    """vmat[b] += int chi_mu a^b.grad(chi_nu); a includes the weights"""
    for b in range(len(a)):
        aow = numpy.einsum('npi,np->pi', ao[1:4], a[b])
        vmat[b] += numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)

def get_vxc_cg(ni, mol, grids, xc_code, dms, gauge_orig, max_memory=2000):
    """Meta-GGA term of the first-order Fock matrix with a common gauge
    origin and tau(pi) of Maximoff and Scuseria: int v_tau/2 chi_mu
    A^b.grad(chi_nu) - transpose, A^b = e_b x (r - O) / 2."""
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dms, hermi=1)
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    vmat = numpy.zeros((3,nao,nao))
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, nao, 1, max_memory):
        rho = make_rho(0, ao, mask, 'MGGA')
        vtau = ni.eval_xc(xc_code, rho, 0, deriv=1)[1][3]
        _ms_sum_(vmat, mol, ao, coords - numpy.asarray(gauge_orig),
                 weight * vtau * .5, mask, shls_slice, ao_loc)
    return vmat - vmat.transpose(0,2,1)

def current_response(ni, mol, grids, xc_code, dm0, dms, max_memory=2000):
    """Induced potential of the current density for Dobson's tau:
    int (v_tau/2n) j[dm].(chi_mu grad chi_nu - chi_nu grad chi_mu) with
    j[dm] = sum_mn dm_nm chi_m grad chi_n, for antisymmetric dm."""
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dm0, hermi=1)
    dms = numpy.asarray(dms).reshape(-1,nao,nao)
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    vmat = numpy.zeros((len(dms),nao,nao))
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, nao, 1, max_memory):
        rho = make_rho(0, ao, mask, 'MGGA')
        vtau = ni.eval_xc(xc_code, rho, 0, deriv=1)[1][3]
        k = _current_kernel(rho[0], vtau) * weight * .5
        j = numpy.empty((len(dms),3,weight.size))
        for i, dm in enumerate(dms):
            c = numpy.dot(ao[0], dm.T)
            for d in range(3):
                j[i,d] = numpy.einsum('pi,pi->p', c, ao[1+d])
        _current_sum_(vmat, mol, ao, j*k, mask, shls_slice, ao_loc)
    return vmat - vmat.transpose(0,2,1)

XX, XY, XZ = 0, 1, 2
YX, YY, YZ = 3, 4, 5
ZX, ZY, ZZ = 6, 7, 8
def _gga_sum_(vmat, mol, ao, giao, wv, mask, shls_slice, ao_loc):
    aow = numpy.einsum('pi,p->pi', giao[XX], wv[1])
    aow+= numpy.einsum('pi,p->pi', giao[YX], wv[2])
    aow+= numpy.einsum('pi,p->pi', giao[ZX], wv[3])
    vmat[0] += numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)
    aow = numpy.einsum('pi,p->pi', giao[XY], wv[1])
    aow+= numpy.einsum('pi,p->pi', giao[YY], wv[2])
    aow+= numpy.einsum('pi,p->pi', giao[ZY], wv[3])
    vmat[1] += numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)
    aow = numpy.einsum('pi,p->pi', giao[XZ], wv[1])
    aow+= numpy.einsum('pi,p->pi', giao[YZ], wv[2])
    aow+= numpy.einsum('pi,p->pi', giao[ZZ], wv[3])
    vmat[2] += numint._dot_ao_ao(mol, ao[0], aow, mask, shls_slice, ao_loc)


def get_fock(nmrobj, dm0=None, gauge_orig=None):
    '''First order Fock matrix wrt external magnetic field'''
    if dm0 is None: dm0 = nmrobj._scf.make_rdm1()
    if gauge_orig is None: gauge_orig = nmrobj.gauge_orig

    mol = nmrobj.mol

    if gauge_orig is None:
        log = logger.Logger(nmrobj.stdout, nmrobj.verbose)
        log.debug('First-order GIAO Fock matrix')

        h1 = -.5 * mol.intor('int1e_giao_irjxp', 3)
        h1 -= mol.intor_asymmetric('int1e_ignuc', 3)
        if mol.has_ecp():
            h1 -= mol.intor_asymmetric('ECPscalar_ignuc', 3)
        h1 -= mol.intor('int1e_igkin', 3)

        mf = nmrobj._scf
        ni = mf._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)

        mem_now = lib.current_memory()[0]
        max_memory = max(2000, mf.max_memory*.9-mem_now)
        # Attach mo_coeff and mo_occ to improve get_vxc_giao efficiency
        dm0 = lib.tag_array(dm0, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
        h1 -= get_vxc_giao(ni, mol, mf.grids, mf.xc, dm0,
                           max_memory=max_memory, verbose=nmrobj.verbose,
                           tau_gauge=_tau_gauge_of(nmrobj) or 'dobson')

        intor = mol._add_suffix('int2e_ig1')
        # LC functionals can have long-range exchange even when hyb is zero.
        if abs(hyb) > 1e-10 or abs(omega) > 1e-10:
            vj, vk = rhf_nmr.get_jk(mol, dm0)
            h1 += vj - .5 * hyb * vk
            if abs(omega) > 1e-10:
                with mol.with_range_coulomb(omega):
                    h1 -= .5*(alpha-hyb) * rhf_nmr.get_jk(mol, dm0)[1]
        else:
            vj = _vhf.direct_mapdm(intor, 'a4ij', 'lk->s1ij',
                                   dm0, 3, mol._atm, mol._bas, mol._env)
            h1 -= vj
    else:
        with mol.with_common_origin(gauge_orig):
            h1 = -.5 * mol.intor('int1e_cg_irxp', 3)
        mf = nmrobj._scf
        ni = mf._numint
        if _tau_gauge_of(nmrobj) == 'ms':
            h1 -= get_vxc_cg(ni, mol, mf.grids, mf.xc, dm0, gauge_orig,
                             max(2000, mf.max_memory*.9-lib.current_memory()[0]))
    if nmrobj.chkfile:
        lib.chkfile.dump(nmrobj.chkfile, 'nmr/h1', h1)
    return h1

def gen_vind(mf, mo_coeff, mo_occ, tau_gauge='dobson'):
    '''Induced potential: exact exchange of hybrid functionals and, for
    meta-GGA functionals with Dobson's tau, the response of the current
    density.'''
    ni = mf._numint
    mol = mf.mol
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    current = ni._xc_type(mf.xc) == 'MGGA' and tau_gauge == 'dobson'
    if hybrid:
        vresp = mf.gen_response(singlet=True, hermi=2)
    occidx = mo_occ > 0
    orbo = mo_coeff[:,occidx]
    nocc = orbo.shape[1]
    nao, nmo = mo_coeff.shape
    dm0 = mf.make_rdm1(mo_coeff, mo_occ)
    def vind(mo1):
        dm1 = [reduce(numpy.dot, (mo_coeff, x*2, orbo.T.conj()))
               for x in mo1.reshape(-1,nmo,nocc)]
        dm1 = numpy.asarray([d1-d1.conj().T for d1 in dm1])
        v1 = 0
        if hybrid:
            v1 = v1 + vresp(dm1)
        if current:
            max_memory = max(2000, mf.max_memory*.9-lib.current_memory()[0])
            v1 = v1 + current_response(ni, mol, mf.grids, mf.xc, dm0, dm1, max_memory)
        v1mo = lib.einsum('xpq,pi,qj->xij', v1, mo_coeff.conj(), orbo)
        return v1mo.ravel()
    return vind

def solve_mo1(nmrobj, mo_energy=None, mo_coeff=None, mo_occ=None,
              h1=None, s1=None, with_cphf=None):
    if with_cphf is None:
        with_cphf = nmrobj.cphf
    mf = nmrobj._scf
    if mo_coeff is None: mo_coeff = mf.mo_coeff
    if mo_occ is None: mo_occ = mf.mo_occ
    if with_cphf and not callable(with_cphf):
        libxc = mf._numint.libxc
        tau_gauge = _tau_gauge_of(nmrobj)
        if libxc.is_hybrid_xc(mf.xc) or tau_gauge == 'dobson':
            with_cphf = gen_vind(mf, mo_coeff, mo_occ, tau_gauge or 'dobson')
        else:
            with_cphf = False
    return rhf_nmr.solve_mo1(nmrobj, mo_energy, mo_coeff, mo_occ,
                             h1, s1, with_cphf)

class NMR(rhf_nmr.NMR):
    '''Shielding tensors with Kohn-Sham DFT.

    Attributes:
        tau_gauge : str
            How the kinetic energy density of meta-GGA functionals is made
            gauge invariant: 'dobson' (default), tau - |j_p|^2/2n, which
            couples the response to the induced current density; 'ms',
            1/2 sum |(p+A) phi|^2 with the vector potential of the external
            field (Maximoff and Scuseria); 'none', the field-free tau, which
            depends on the gauge origin and is meant for tests.
    '''
    def __init__(self, scf_method):
        rhf_nmr.NMR.__init__(self, scf_method)
        self.tau_gauge = 'dobson'
        self._keys = self._keys.union(['tau_gauge'])

    def dump_flags(self, verbose=None):
        rhf_nmr.NMR.dump_flags(self, verbose)
        if self._scf._numint._xc_type(self._scf.xc) == 'MGGA':
            logger.info(self, 'gauge treatment of tau (meta-GGA) = %s', self.tau_gauge)
        return self

    get_fock = get_fock
    solve_mo1 = solve_mo1

from pyscf import dft
dft.rks.RKS.NMR = dft.rks_symm.RKS.NMR = lib.class_as_method(NMR)


if __name__ == '__main__':
    from pyscf import gto
    from pyscf import dft
    mol = gto.Mole()
    mol.verbose = 0
    mol.output = None

    mol.atom = [
        ['Ne' , (0. , 0. , 0.)], ]
    mol.basis='631g'
    mol.build()

    mf = dft.RKS(mol)
    mf.kernel()
    nmr = mf.NMR()
    msc = nmr.kernel() # _xx,_yy,_zz = 55.131555
    print(lib.finger(msc) -  110.73521186810918)

    mol.atom = [
        [1   , (0. , 0. , .917)],
        ['F' , (0. , 0. , 0.  )], ]
    mol.basis = '6-31g'
    mol.build()

    mf = dft.RKS(mol)
    mf.kernel()
    nmr = NMR(mf)
    msc = nmr.kernel() # _xx,_yy = 368.881201, _zz = 482.413385
    print(lib.finger(msc) - -131.70852986500839)

    mol.basis = 'ccpvdz'
    mol.build(0, 0)
    mf = dft.RKS(mol)
    mf.xc = 'b3lyp'
    mf.kernel()
    nmr = NMR(mf)
    msc = nmr.kernel() # _xx,_yy = 387.102778, _zz = 482.207925
    print(lib.finger(msc) - -132.27069885713573)
