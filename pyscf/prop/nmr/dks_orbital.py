#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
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
Kernel potential of pyscf.prop.nmr.dks in the occupied orbitals.

OrbitalKernel(c1) returns V[D1] C0 for D1 = c1 C0^+ + C0 c1^+, the quantity
needed by the response equations, without forming D1 or V:

* the spinors psi0 = Phi C0 and psi1 = Phi c1 are evaluated on the grid, and
  the densities are sums over occupied spinors;
* V C0 is the integral of Phi^+ (and its gradient) with the potential times
  psi0.

With N basis functions and O occupied spinors a contraction costs
points x N x O instead of points x N x N. The spinor basis functions are
fixed combinations of real spherical functions chi (large component) and of
their derivatives, sigma.p chi (small component), so all contractions on the
grid are real matrix products.

Arrays on the grid keep the points in the last dimension. A two-spinor is
stored as four real functions: Re a, Im a, Re b, Im b.
'''

import numpy
from pyscf import lib
from pyscf.dft.numint import _contract_rho, _scale_ao, BLKSIZE

# Re(psi^+ sigma_i phi) = sum sign * psi[s] * phi[t]
_SIGMA = (((0, 2, 1), (1, 3, 1), (2, 0, 1), (3, 1, 1)),
          ((0, 3, 1), (1, 2, -1), (2, 1, -1), (3, 0, 1)),
          ((0, 0, 1), (1, 1, 1), (2, 2, -1), (3, 3, -1)))
# -i sigma_q f: real component t is sign * f[s], _SIGMA_P[q][t] = (s, sign)
_SIGMA_P = (((3, 1), (2, -1), (1, 1), (0, -1)),
            ((2, -1), (3, -1), (0, 1), (1, 1)),
            ((1, 1), (0, -1), (3, -1), (2, 1)))
# position of d_p d_q in the order of GTOval_sph_deriv2
_SECOND = ((4, 5, 6), (5, 7, 8), (6, 8, 9))


def _sigma_rho(bra, ket):
    '''Re sum_i bra_i^+ sigma ket_i on the grid, shape (3, ngrids).'''
    return numpy.array([sum(sign * _contract_rho(bra[s].T, ket[t].T)
                            for s, t, sign in terms) for terms in _SIGMA])


def _real_rho(bra, ket):
    '''Re sum_i bra_i^+ ket_i on the grid.'''
    return sum(_contract_rho(bra[s].T, ket[s].T) for s in range(4))


def _imag_rho(bra, ket):
    '''Im sum_i bra_i^+ ket_i on the grid.'''
    return (_contract_rho(bra[0].T, ket[1].T) - _contract_rho(bra[1].T, ket[0].T) +
            _contract_rho(bra[2].T, ket[3].T) - _contract_rho(bra[3].T, ket[2].T))


def _weights(w, u=None):
    '''Real matrix (target, source, ngrids) of the operator w.sigma + i u on
    the four real functions of a two-spinor.'''
    m = numpy.zeros((4, 4, w.shape[-1]))
    for terms, wi in zip(_SIGMA, w):
        for s, t, sign in terms:
            m[s,t] += sign * wi
    if u is not None:
        m[0,1] -= u
        m[1,0] += u
        m[2,3] -= u
        m[3,2] += u
    return m


class OrbitalKernel:
    '''Callable c1 (nset, n4c, nocc) -> V[c1 C0^+ + C0 c1^+] C0.

    kern is the triplet kernel (nvar, nvar, ngrids) of closed_shell_kernel,
    kcur the kernel of the current density or None, orbo the occupied
    spinors C0 and sign the relative sign of the small component in the spin
    density. The basis functions and psi0 on the grid are kept between calls
    as far as they fit into max_memory (MB).
    '''
    def __init__(self, mol, grids, kern, orbo, sign, kcur=None, max_memory=2000,
                 blksize=None):
        self.mol = mol
        self.grids = grids
        self.kern = kern
        self.kcur = kcur
        self.sign = sign
        self.nvar = kern.shape[0]
        self.ncomp = 1 if self.nvar == 1 else 4
        self.n2c = mol.nao_2c()
        self.nocc = orbo.shape[1]
        ca, cb = mol.sph2spinor_coeff()
        self.c2s = numpy.asarray(ca), numpy.asarray(cb)
        self.nao = self.c2s[0].shape[0]
        self.c0 = self._coefficients(orbo[None])
        if blksize is None:
            blksize = BLKSIZE * 64
        self.blksize = max(1, blksize // BLKSIZE) * BLKSIZE
        self.max_memory = max_memory
        self._cache = {}
        self._cached = 0

    def _coefficients(self, c):
        '''Real coefficients (2, nset*4*nocc, nao) in the basis of real
        spherical functions; the first index is large, small.'''
        out = numpy.empty((2, len(c), 4, c.shape[2], self.nao))
        for k, x in enumerate(c):
            for ls in (0, 1):
                part = x[ls*self.n2c:(ls+1)*self.n2c]
                for s in (0, 1):
                    f = lib.dot(self.c2s[s], numpy.asarray(part, order='C')).T
                    out[ls,k,2*s] = f.real
                    out[ls,k,2*s+1] = f.imag
        return out

    def _spinors(self, chi, coeff):
        '''Large and small spinors on the grid with their gradients (GGA),
        shape (2, ncomp, nset, 4, nocc, ngrids).'''
        nset = coeff.shape[1]
        ng = chi.shape[-1]
        nrow = nset * 4 * self.nocc
        psi = numpy.zeros((2, self.ncomp, nrow, ng))
        large = coeff[0].reshape(nrow, self.nao)
        for p in range(self.ncomp):
            lib.ddot(large, chi[p], 1, psi[0,p], 0)
        for q in range(3):
            c = numpy.empty_like(coeff[1])
            for t, (s, sign) in enumerate(_SIGMA_P[q]):
                c[:,t] = sign * coeff[1][:,s]
            c = c.reshape(nrow, self.nao)
            for p in range(self.ncomp):
                lib.ddot(c, chi[1+q if p == 0 else _SECOND[p-1][q]], 1, psi[1,p], 1)
        return psi.reshape(2, self.ncomp, nset, 4, self.nocc, ng)

    def _integrate(self, chi, x, out):
        '''Add the integrals of the basis functions (and gradients) with
        x (2, ncomp, nset, 4, nocc, ngrids) to out (2, nset, 4, nocc, nao):
        the adjoint of _spinors.'''
        nset = x.shape[2]
        x = x.reshape(2, self.ncomp, -1, x.shape[-1])
        large = out[0].reshape(-1, self.nao)
        for p in range(self.ncomp):
            lib.ddot(x[0,p], chi[p].T, 1, large, 1)
        for q in range(3):
            r = numpy.zeros((x.shape[2], self.nao))
            for p in range(self.ncomp):
                lib.ddot(x[1,p], chi[1+q if p == 0 else _SECOND[p-1][q]].T, 1, r, 1)
            r = r.reshape(nset, 4, self.nocc, self.nao)
            for t, (s, sign) in enumerate(_SIGMA_P[q]):
                out[1][:,s] += sign * r[:,t]

    def _block(self, p0, p1):
        '''Basis functions (ncomp, nao, ngrids) and occupied spinors.'''
        if p0 in self._cache:
            return self._cache[p0]
        grids = self.grids
        deriv = 1 if self.nvar == 1 else 2
        non0tab = grids.non0tab
        if non0tab is not None:
            non0tab = non0tab[p0//BLKSIZE:]
        chi = self.mol.eval_gto('GTOval_sph_deriv%d' % deriv, grids.coords[p0:p1],
                                non0tab=non0tab, cutoff=grids.cutoff)
        chi = numpy.asarray(chi.transpose(0, 2, 1), order='C')
        psi0 = self._spinors(chi, self.c0)[:,:,0]
        size = (chi.nbytes + psi0.nbytes) / 1e6
        if self._cached + size < self.max_memory:
            self._cache[p0] = chi, psi0
            self._cached += size
        return chi, psi0

    def _potential(self, psi0, psi1, kern, kcur, weight, out):
        '''Potential of the first-order densities times psi0, in the form
        needed by _integrate, for one perturbation.'''
        sc2 = (.5 / lib.param.LIGHT_SPEED)**2
        nvar = self.nvar
        m = numpy.zeros((3, nvar, weight.size))
        j = 0
        for ls, fac in ((0, 1.), (1, self.sign * sc2)):
            a, b = psi0[ls], psi1[ls]
            m[:,0] += 2 * fac * _sigma_rho(a[0], b[0])
            for p in range(1, self.ncomp):
                m[:,p] += 2 * fac * (_sigma_rho(a[p], b[0]) + _sigma_rho(a[0], b[p]))
                if nvar == 5:
                    m[:,4] += fac * _sigma_rho(a[p], b[p])
            if kcur is not None:
                j = j + (1. if ls == 0 else sc2) * numpy.array(
                    [_imag_rho(a[0], b[p]) - _imag_rho(a[p], b[0]) for p in (1, 2, 3)])
        v = lib.einsum('ixg,xyg->iyg', m, kern) * weight
        for ls, fac in ((0, 1.), (1, self.sign * sc2)):
            u = None
            if kcur is not None:
                u = .5 * j * kcur * weight * (1. if ls == 0 else sc2)
            src = psi0[ls].reshape(self.ncomp*4, self.nocc, -1)
            # psi0 and its gradients, multiplying Phi^+
            w = [_weights(fac * v[:,0])]
            for p in range(1, self.ncomp):
                w.append(_weights(fac * v[:,p], None if u is None else -u[p-1]))
            self._scale(src, numpy.concatenate(w, axis=1), out[ls,0])
            # psi0 (and for tau its gradient), multiplying (d_p Phi)^+
            for p in range(1, self.ncomp):
                w = _weights(fac * v[:,p], None if u is None else u[p-1])
                if nvar == 5:
                    w = numpy.concatenate([w, _weights(.5 * fac * v[:,4])], axis=1)
                    s = numpy.concatenate([src[:4], src[4*p:4*p+4]])
                else:
                    s = src[:4]
                self._scale(s, w, out[ls,p])

    @staticmethod
    def _scale(src, w, out):
        for t in range(4):
            _scale_ao(src.transpose(0, 2, 1), w[t], out=out[t])

    def __call__(self, c1):
        c1 = numpy.asarray(c1).reshape(-1, 2*self.n2c, self.nocc)
        nset = len(c1)
        coeff = self._coefficients(c1)
        res = numpy.zeros((2, nset, 4, self.nocc, self.nao))
        ngrids = self.grids.weights.size
        for p0 in range(0, ngrids, self.blksize):
            p1 = min(ngrids, p0 + self.blksize)
            chi, psi0 = self._block(p0, p1)
            psi1 = self._spinors(chi, coeff)
            x = numpy.empty_like(psi1)
            kcur = None if self.kcur is None else self.kcur[p0:p1]
            for k in range(nset):
                out = x[:,:,k]
                self._potential(psi0, psi1[:,:,k], self.kern[...,p0:p1], kcur,
                                self.grids.weights[p0:p1], out)
            self._integrate(chi, x, res)
        v = numpy.empty((nset, 2*self.n2c, self.nocc), dtype=numpy.complex128)
        for k in range(nset):
            for ls in (0, 1):
                f = res[ls,k]
                v[k,ls*self.n2c:(ls+1)*self.n2c] = sum(
                    lib.dot(self.c2s[s].conj().T, numpy.asarray((f[2*s] + 1j*f[2*s+1]).T, order='C'))
                    for s in (0, 1))
        return v


class OpenShellKernel(OrbitalKernel):
    '''The same for a determinant with a spin density: kern is the kernel
    (4, nvar, 4, nvar, ngrids) in (n, m) of pyscf.prop.nmr.dks_ku, and the
    first-order charge density takes part.'''
    def __init__(self, mol, grids, kern, orbo, sign, max_memory=2000, blksize=None):
        OrbitalKernel.__init__(self, mol, grids, kern[0], orbo, sign, None,
                               max_memory, blksize)
        self.kern = kern

    def _potential(self, psi0, psi1, kern, kcur, weight, out):
        sc2 = (.5 / lib.param.LIGHT_SPEED)**2
        nvar = self.nvar
        factors = ((1., 1.), (sc2, self.sign * sc2))    # charge, spin
        rho = numpy.zeros((4, nvar, weight.size))
        for ls, (fn, fm) in enumerate(factors):
            a, b = psi0[ls], psi1[ls]
            rho[0,0] += 2 * fn * _real_rho(a[0], b[0])
            rho[1:,0] += 2 * fm * _sigma_rho(a[0], b[0])
            for p in range(1, self.ncomp):
                rho[0,p] += 2 * fn * (_real_rho(a[p], b[0]) + _real_rho(a[0], b[p]))
                rho[1:,p] += 2 * fm * (_sigma_rho(a[p], b[0]) + _sigma_rho(a[0], b[p]))
        v = numpy.einsum('sxtyg,tyg->sxg', kern, rho) * weight
        for ls, (fn, fm) in enumerate(factors):
            src = psi0[ls].reshape(self.ncomp*4, self.nocc, -1)
            w = []
            for p in range(self.ncomp):
                wp = _weights(fm * v[1:,p])
                for s in range(4):
                    wp[s,s] += fn * v[0,p]
                w.append(wp)
            # psi0 and its gradients, multiplying Phi^+
            self._scale(src, numpy.concatenate(w, axis=1), out[ls,0])
            # psi0, multiplying (d_p Phi)^+
            for p in range(1, self.ncomp):
                self._scale(src[:4], w[p], out[ls,p])
