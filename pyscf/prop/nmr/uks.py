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
from pyscf.prop.nmr import rks as rks_nmr
from pyscf.prop.nmr import uhf as uhf_nmr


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

    vmat = numpy.zeros((2,3,nao,nao))
    if xctype == 'LDA':
        buf = numpy.empty((4,blksize,nao))
        ao_deriv = 0
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory,
                                 blksize=blksize, buf=buf):
            rho_a = make_rho(0, ao, mask, 'LDA')
            rho_b = make_rho(1, ao, mask, 'LDA')
            vxc = ni.eval_xc(xc_code, (rho_a, rho_b), 1, deriv=1)[1]
            vrho = vxc[0]
            giao = mol.eval_gto('GTOval_ig', coords, comp=3,
                                non0tab=mask, out=buf[1:])
            aow = numpy.einsum('pi,p->pi', ao, weight*vrho[:,0])
            vmat[0,0] += numint._dot_ao_ao(mol, aow, giao[0], mask, shls_slice, ao_loc)
            vmat[0,1] += numint._dot_ao_ao(mol, aow, giao[1], mask, shls_slice, ao_loc)
            vmat[0,2] += numint._dot_ao_ao(mol, aow, giao[2], mask, shls_slice, ao_loc)
            aow = numpy.einsum('pi,p->pi', ao, weight*vrho[:,1])
            vmat[1,0] += numint._dot_ao_ao(mol, aow, giao[0], mask, shls_slice, ao_loc)
            vmat[1,1] += numint._dot_ao_ao(mol, aow, giao[1], mask, shls_slice, ao_loc)
            vmat[1,2] += numint._dot_ao_ao(mol, aow, giao[2], mask, shls_slice, ao_loc)
            vxc = vrho = aow = None

    elif xctype == 'GGA':
        buf = numpy.empty((10,blksize,nao))
        ao_deriv = 1
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory,
                                 blksize=blksize, buf=buf):
            rho_a = make_rho(0, ao, mask, 'GGA')
            rho_b = make_rho(1, ao, mask, 'GGA')
            vxc = ni.eval_xc(xc_code, (rho_a,rho_b), 1, deriv=1)[1]
            vrho, vsigma = vxc[:2]
            giao = mol.eval_gto('GTOval_ig', coords, 3, non0tab=mask, out=buf[4:])

            wva = numpy.empty_like(rho_a)
            wva[0]  = weight * vrho[:,0]
            wva[1:] = rho_a[1:] * (weight * vsigma[:,0] * 2)  # sigma_uu
            wva[1:]+= rho_b[1:] * (weight * vsigma[:,1])      # sigma_ud
            wvb = numpy.empty_like(rho_b)
            wvb[0]  = weight * vrho[:,1]
            wvb[1:] = rho_b[1:] * (weight * vsigma[:,2] * 2)  # sigma_dd
            wvb[1:]+= rho_a[1:] * (weight * vsigma[:,1])      # sigma_ud

            aow = numpy.einsum('npi,np->pi', ao[:4], wva)
            vmat[0,0] += numint._dot_ao_ao(mol, aow, giao[0], mask, shls_slice, ao_loc)
            vmat[0,1] += numint._dot_ao_ao(mol, aow, giao[1], mask, shls_slice, ao_loc)
            vmat[0,2] += numint._dot_ao_ao(mol, aow, giao[2], mask, shls_slice, ao_loc)
            aow = numpy.einsum('npi,np->pi', ao[:4], wvb)
            vmat[1,0] += numint._dot_ao_ao(mol, aow, giao[0], mask, shls_slice, ao_loc)
            vmat[1,1] += numint._dot_ao_ao(mol, aow, giao[1], mask, shls_slice, ao_loc)
            vmat[1,2] += numint._dot_ao_ao(mol, aow, giao[2], mask, shls_slice, ao_loc)

            giao = mol.eval_gto('GTOval_ipig', coords, 9, non0tab=mask, out=buf[1:])
            rks_nmr._gga_sum_(vmat[0], mol, ao, giao, wva, mask, shls_slice, ao_loc)
            rks_nmr._gga_sum_(vmat[1], mol, ao, giao, wvb, mask, shls_slice, ao_loc)
            vxc = vrho = vsigma = aow = None
    elif xctype == 'MGGA':
        rks_nmr._check_tau_gauge(tau_gauge)
        dm0 = numpy.asarray(dms)
        buf = numpy.empty((9,blksize,nao))
        buf1 = numpy.empty((3,blksize,nao))
        ao_deriv = 1
        for ao, mask, weight, coords \
                in ni.block_loop(mol, grids, nao, ao_deriv, max_memory,
                                 blksize=blksize):
            rho = (make_rho(0, ao, mask, 'MGGA'), make_rho(1, ao, mask, 'MGGA'))
            vxc = ni.eval_xc(xc_code, rho, 1, deriv=1)[1]
            vrho, vsigma, vtau = vxc[0], vxc[1], vxc[3]
            rks_nmr._check_no_laplacian(vxc)
            ig = mol.eval_gto('GTOval_ig', coords, 3, non0tab=mask, out=buf1)
            ipig = mol.eval_gto('GTOval_ipig', coords, 9, non0tab=mask, out=buf)
            for s in (0, 1):
                wv = numpy.empty((4,weight.size))
                wv[0]  = weight * vrho[:,s]
                wv[1:] = rho[s][1:4] * (weight * vsigma[:,2*s] * 2)  # sigma_uu, sigma_dd
                wv[1:]+= rho[1-s][1:4] * (weight * vsigma[:,1])      # sigma_ud
                aow = numpy.einsum('npi,np->pi', ao[:4], wv)
                for b in range(3):
                    vmat[s,b] += numint._dot_ao_ao(mol, aow, ig[b], mask, shls_slice, ao_loc)
                rks_nmr._gga_sum_(vmat[s], mol, ao, ipig, wv, mask, shls_slice, ao_loc)

                wt = weight * vtau[:,s] * .5
                rks_nmr._tau_sum_(vmat[s], mol, ao, ipig, wt, mask, shls_slice, ao_loc)
                if tau_gauge == 'ms':
                    rks_nmr._ms_sum_(vmat[s], mol, ao, coords, wt, mask, shls_slice, ao_loc)
                elif tau_gauge == 'dobson':
                    jcur = rks_nmr._giao_current(ao, ig, ipig, dm0[s])
                    jcur *= rks_nmr._current_kernel(rho[s][0], vtau[:,s]) * weight * .5
                    rks_nmr._current_sum_(vmat[s], mol, ao, -jcur, mask, shls_slice, ao_loc)
            rho = vxc = vrho = vsigma = vtau = wv = aow = None

    return vmat - vmat.transpose(0,1,3,2)

def get_vxc_cg(ni, mol, grids, xc_code, dms, gauge_orig, max_memory=2000):
    """Meta-GGA term of the first-order Fock matrices with a common gauge
    origin and tau(pi) of Maximoff and Scuseria; see rks.get_vxc_cg."""
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dms, hermi=1)
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    vmat = numpy.zeros((2,3,nao,nao))
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, nao, 1, max_memory):
        rho = (make_rho(0, ao, mask, 'MGGA'), make_rho(1, ao, mask, 'MGGA'))
        vtau = ni.eval_xc(xc_code, rho, 1, deriv=1)[1][3]
        for s in (0, 1):
            rks_nmr._ms_sum_(vmat[s], mol, ao, coords - numpy.asarray(gauge_orig),
                             weight * vtau[:,s] * .5, mask, shls_slice, ao_loc)
    return vmat - vmat.transpose(0,1,3,2)

def current_response(ni, mol, grids, xc_code, dm0, dms, max_memory=2000):
    """Induced potential of the current density of each spin for Dobson's
    tau, tau_s - |j_s|^2/2n_s; dms has the shape (2, nset, nao, nao). See
    rks.current_response."""
    make_rho, nset, nao = ni._gen_rho_evaluator(mol, dm0, hermi=1)
    dms = numpy.asarray(dms).reshape(2,-1,nao,nao)
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()
    vmat = numpy.zeros(dms.shape)
    for ao, mask, weight, coords \
            in ni.block_loop(mol, grids, nao, 1, max_memory):
        rho = (make_rho(0, ao, mask, 'MGGA'), make_rho(1, ao, mask, 'MGGA'))
        vtau = ni.eval_xc(xc_code, rho, 1, deriv=1)[1][3]
        for s in (0, 1):
            k = rks_nmr._current_kernel(rho[s][0], vtau[:,s]) * weight * .5
            j = numpy.empty((dms.shape[1],3,weight.size))
            for i, dm in enumerate(dms[s]):
                c = numpy.dot(ao[0], dm.T)
                for d in range(3):
                    j[i,d] = numpy.einsum('pi,pi->p', c, ao[1+d])
            rks_nmr._current_sum_(vmat[s], mol, ao, j*k, mask, shls_slice, ao_loc)
    return vmat - vmat.transpose(0,1,3,2)

def get_fock(nmrobj, dm0=None, gauge_orig=None):
    '''First order Fock matrix wrt external magnetic field'''
    if dm0 is None: dm0 = nmrobj._scf.make_rdm1()
    if gauge_orig is None: gauge_orig = nmrobj.gauge_orig

    mol = nmrobj.mol

    if gauge_orig is None:
        log = logger.Logger(nmrobj.stdout, nmrobj.verbose)
        log.debug('First-order GIAO Fock matrix')

        mf = nmrobj._scf
        ni = mf._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)

        mem_now = lib.current_memory()[0]
        max_memory = max(2000, mf.max_memory*.9-mem_now)
        # Attach mo_coeff and mo_occ to improve get_vxc_giao efficiency
        dm0 = lib.tag_array(dm0, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
        h1 = -get_vxc_giao(ni, mol, mf.grids, mf.xc, dm0,
                           max_memory=max_memory, verbose=nmrobj.verbose,
                           tau_gauge=nmrobj.tau_gauge)

        intor = mol._add_suffix('int2e_ig1')
        # LC functionals can have long-range exchange even when hyb is zero.
        if abs(hyb) > 1e-10 or abs(omega) > 1e-10:
            vj, vk = rhf_nmr.get_jk(mol, dm0)
            h1 += vj[0] + vj[1] - hyb * vk
            if abs(omega) > 1e-10:
                with mol.with_range_coulomb(omega):
                    h1 -= (alpha-hyb) * rhf_nmr.get_jk(mol, dm0)[1]
        else:
            vj = _vhf.direct_mapdm(intor, 'a4ij', 'lk->s1ij',
                                   dm0, 3, mol._atm, mol._bas, mol._env)
            h1 -= vj[0] + vj[1]

        h1 -= .5 * mol.intor('int1e_giao_irjxp', 3)
        h1 -= mol.intor_asymmetric('int1e_ignuc', 3)
        if mol.has_ecp():
            h1 -= mol.intor_asymmetric('ECPscalar_ignuc', 3)
        h1 -= mol.intor('int1e_igkin', 3)
    else:
        with mol.with_common_origin(gauge_orig):
            h1 = -.5 * mol.intor('int1e_cg_irxp', 3)
            h1 = numpy.array((h1, h1))
        mf = nmrobj._scf
        ni = mf._numint
        if ni._xc_type(mf.xc) == 'MGGA':
            rks_nmr._check_tau_gauge(nmrobj.tau_gauge)
            if nmrobj.tau_gauge == 'ms':
                h1 -= get_vxc_cg(ni, mol, mf.grids, mf.xc, dm0, gauge_orig,
                                 max(2000, mf.max_memory*.9-lib.current_memory()[0]))
    if nmrobj.chkfile:
        lib.chkfile.dump(nmrobj.chkfile, 'nmr/h1', h1)
    return h1

def gen_vind(mf, mo_coeff, mo_occ, tau_gauge='dobson'):
    '''Induced potential: exact exchange of hybrid functionals and, for
    meta-GGA functionals with Dobson's tau, the response of the current
    density of each spin.'''
    ni = mf._numint
    mol = mf.mol
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    current = ni._xc_type(mf.xc) == 'MGGA' and tau_gauge == 'dobson'
    if hybrid:
        vresp = mf.gen_response(hermi=2)
    occidxa = mo_occ[0] > 0
    occidxb = mo_occ[1] > 0
    orboa = mo_coeff[0][:,occidxa]
    orbob = mo_coeff[1][:,occidxb]
    nocca = orboa.shape[1]
    noccb = orbob.shape[1]
    nao, nmo = mo_coeff[0].shape
    dm0 = mf.make_rdm1(mo_coeff, mo_occ)
    def vind(mo1):
        nset = mo1.shape[0]
        mo1a = mo1[:,:nocca*nmo].reshape(nset,nmo,nocca)
        mo1b = mo1[:,nocca*nmo:].reshape(nset,nmo,noccb)
        dm1a = [reduce(numpy.dot, (mo_coeff[0], x, orboa.T.conj())) for x in mo1a]
        dm1b = [reduce(numpy.dot, (mo_coeff[1], x, orbob.T.conj())) for x in mo1b]
        dm1 = numpy.asarray(([d1-d1.conj().T for d1 in dm1a],
                             [d1-d1.conj().T for d1 in dm1b]))
        v1ao = 0
        if hybrid:
            v1ao = v1ao + vresp(dm1)
        if current:
            max_memory = max(2000, mf.max_memory*.9-lib.current_memory()[0])
            v1ao = v1ao + current_response(ni, mol, mf.grids, mf.xc, dm0, dm1, max_memory)
        v1a = [reduce(numpy.dot, (mo_coeff[0].T.conj(), x, orboa)) for x in v1ao[0]]
        v1b = [reduce(numpy.dot, (mo_coeff[1].T.conj(), x, orbob)) for x in v1ao[1]]
        v1mo = numpy.hstack((numpy.asarray(v1a).reshape(nset,-1),
                             numpy.asarray(v1b).reshape(nset,-1)))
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
        mgga = mf._numint._xc_type(mf.xc) == 'MGGA'
        if mgga:
            rks_nmr._check_tau_gauge(nmrobj.tau_gauge)
        if libxc.is_hybrid_xc(mf.xc) or (mgga and nmrobj.tau_gauge == 'dobson'):
            with_cphf = gen_vind(mf, mo_coeff, mo_occ, nmrobj.tau_gauge)
        else:
            with_cphf = False
    return uhf_nmr.solve_mo1(nmrobj, mo_energy, mo_coeff, mo_occ,
                             h1, s1, with_cphf)


class NMR(uhf_nmr.NMR):
    '''Shielding tensors (orbital part) with unrestricted Kohn-Sham DFT.
    tau_gauge: see pyscf.prop.nmr.rks.NMR; applied to each spin.'''
    def __init__(self, scf_method):
        uhf_nmr.NMR.__init__(self, scf_method)
        self.tau_gauge = 'dobson'
        self._keys = self._keys.union(['tau_gauge'])

    def dump_flags(self, verbose=None):
        uhf_nmr.NMR.dump_flags(self, verbose)
        if self._scf._numint._xc_type(self._scf.xc) == 'MGGA':
            logger.info(self, 'gauge treatment of tau (meta-GGA) = %s', self.tau_gauge)
        return self

    get_fock = get_fock
    solve_mo1 = solve_mo1

from pyscf import dft
dft.uks.UKS.NMR = dft.uks_symm.UKS.NMR = lib.class_as_method(NMR)
del(dft)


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

    mf = dft.UKS(mol)
    mf.kernel()
    nmr = mf.NMR()
    msc = nmr.kernel() # _xx,_yy,_zz = 55.131555
    print(lib.finger(msc) -  110.73521186810918)

    mol.atom = [
        [1   , (0. , 0. , .917)],
        ['F' , (0. , 0. , 0.  )], ]
    mol.basis = {'H': '6-31g',
                 'F': '6-31g',}
    mol.build()

    mf = dft.UKS(mol)
    mf.kernel()
    nmr = NMR(mf)
    msc = nmr.kernel() # _xx,_yy = 368.881201, _zz = 482.413385
    print(lib.finger(msc) - -131.70852986500839)

    mol.basis = 'ccpvdz'
    mol.build(0, 0)
    mf = dft.UKS(mol)
    mf.xc = 'b3lyp'
    mf.kernel()
    nmr = NMR(mf)
    msc = nmr.kernel() # _xx,_yy = 387.102778, _zz = 482.207925
    print(lib.finger(msc) - -132.27069885713573)
