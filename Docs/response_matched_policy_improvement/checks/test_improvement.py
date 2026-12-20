"""Small analytic checks for IMPROVEMENT.md, with no training or datasets."""
import math
import unittest

import torch

from matched import match_covariance
from crossover_probe import crossover_moment

DT = torch.float64



def probability_two(rho):
    return .25 + math.asin(rho / math.sqrt(2)) / math.pi


def correlation(b, M, C, lam):
    z = M.T @ b
    return float((b @ z) / ((lam + b @ C @ b) * (z @ torch.linalg.solve(C, z))).sqrt())


def orthant_integral(rho):
    # W1>0, W2<0. Normalized sum and difference are independent N(0,1).
    # Integrate over d=(W1-W2)/sqrt(2)>0, with |(W1+W2)/sqrt(2)|<d.
    # Multiply by two for the opposite order of labels.
    d = torch.linspace(0., 9., 2049, dtype=DT)
    pdf = torch.exp(-.5*d.square()) / math.sqrt(2*math.pi)
    phi = lambda t: .5 * (1+torch.erf(t / math.sqrt(2)))
    y = 2 * pdf * (2*phi(d)-1) * phi(rho*d / math.sqrt(1-rho**2))
    step = float(d[1])
    return float((y[0]+y[-1]+4*y[1:-1:2].sum()+2*y[2:-1:2].sum()) * step/3)


class Improvement(unittest.TestCase):
    def test_independent_groups_crossover_moment(self):
        # Compute the exact expectation by summing all 2^4 sign outcomes
        # for one draw per group. The moment is linear in each of the four
        # innovations conditional on all labels.
        import itertools
        I = torch.eye(16,dtype=DT)
        for v in (1.,9.):
            b = I[0] + math.sqrt(v)*I[-1]
            direction = b/math.sqrt(2+v)
            expected = []
            for labels in itertools.product([0.,1.],repeat=4):
                y = torch.tensor(labels,dtype=DT)[:,None]
                eps = math.sqrt(2/math.pi)*(2*y-1)[...,None]*direction
                moments = crossover_moment(I[:,:2],eps,y)
                expected.append(moments["gap"])
                self.assertAlmostEqual(moments["inside"],1/(2+v))
                self.assertAlmostEqual(moments["total"],(1+v)/(2+v))
            gap = sum(expected)/len(expected)
            self.assertAlmostEqual(gap, ((6.25-1-v)-.25*v*(1+v))/(2+v)**2)
            self.assertEqual(gap>0,v==1.)

    def test_orthant_formula(self):
        for rho in [0., .1, .35, .7, .95, .99]:
            self.assertAlmostEqual(orthant_integral(rho), probability_two(rho), places=8)

    def test_crossover(self):
        D, r, f, lam = 16, 2, .25, 1.
        I = torch.eye(D, dtype=DT)
        P = I[:,:r] @ I[:r]
        a = (D-f*(D-r))/r
        C = a * P + f * (I-P)
        for v in [0., .1, 1., 3., 9.]:
            b = I[0] + v**.5 * I[-1]
            rho = correlation(b, P, C, lam)
            self.assertAlmostEqual(rho**2, a/(lam+a+f*v))
            self.assertGreater(rho, correlation(b, P, I, lam))
            self.assertEqual(rho > correlation(b, I, I, lam),
                             lam * (a-1-v) > f*v*(1+v))

    def test_adversarial_orientation(self):
        n, r, floor, lam = 7, 2, .25, .7
        u, v = .3, 1.5
        gen = torch.Generator().manual_seed(51)
        I = torch.eye(n, dtype=DT)
        P = I[:,:r] @ I[:r]
        a = (n - (n-r)*floor)/r
        optimal = a*P + floor*(I-P)
        rho_star = (a*u/(lam+a*u+floor*v))**.5
        for _ in range(12):
            L = torch.randn(n, n, dtype=DT, generator=gen)
            C = floor * I + (1-floor) * n * (L @ L.T) / L.square().sum()
            L = torch.randn(n, n, dtype=DT, generator=gen)
            M = P @ (L @ L.T) @ P
            _, U = torch.linalg.eigh(C[:r,:r])
            inside = u**.5 * I[:,:r] @ U[:,0]
            outside = v**.5 * I[-1]
            b = inside + (outside if (inside @ C @ outside) >= 0 else -outside)
            self.assertAlmostEqual(correlation(b, P, optimal, lam), rho_star)
            self.assertLess(correlation(b, M, C, lam), rho_star)
            # M may also use scores outside the reachable range.
            M = P @ L
            worst = min(correlation(inside + sign * outside, M, C, lam)
                        for sign in (-1, 1))
            self.assertLess(worst, rho_star)

    def test_ridge_degradation_bound(self):
        D, r, ridge, floor, lam = 5, 2, .01, .25, .3
        gen = torch.Generator().manual_seed(39)
        I = torch.eye(D, dtype=DT)
        for cosine in [.0, .7, .9, .99, .9999]:
            R = math.sqrt(D)*torch.stack((I[0], cosine*I[0]+(1-cosine**2)**.5*I[1]), 1)
            G = R.T @ R/D + ridge*I[:r,:r]
            M = R @ torch.linalg.solve(G, R.T)
            law = match_covariance(R, 1, floor, ridge)
            C = law.root @ law.root.T
            cond = torch.linalg.cond(M[:r,:r])
            a = (D - (D-r)*floor) / r
            for _ in range(6):
                b = torch.randn(D, dtype=DT, generator=gen)
                u, v = b[:r].square().sum(), b[r:].square().sum()
                bound = a*u / ((lam+a*u+floor*v) * cond)
                self.assertGreaterEqual(correlation(b, M, C, lam)**2 + 1e-9, bound)


if __name__ == "__main__":
    unittest.main()
