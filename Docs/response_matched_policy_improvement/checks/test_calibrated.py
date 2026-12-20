"""Fast deterministic checks of the online block API, covariance and score."""
import math
import unittest
import torch

from rmpi import Batch
from matched import match_covariance
from calibrated import Tape, _solve, loo_baseline
from policy_update import Settings, prepare_block, returns_and_weights
from test_response import fixture, DT


class TestCovariance(unittest.TestCase):
    def test_spectrum_and_kkt(self):
        gen = torch.Generator().manual_seed(57)
        for n, d, r in [(3, 12, 2), (6, 3, 1), (1, 2, 2), (6, 1, 2), (1, 3, 0)]:
            R = torch.randn(n*d, r, dtype=DT, generator=gen)
            for floor in [.25, .93, 1.]:
                law = match_covariance(R, n, floor)
                C = law.root @ law.root.T
                self.assertAlmostEqual(float(C.trace()), d)
                self.assertGreaterEqual(float(torch.linalg.eigvalsh(C)[0]), floor - 1e-9)
                self.assertTrue(torch.allclose(law.root @ law.inverse, torch.eye(d, dtype=DT)))
                if r == 0:
                    continue
                metric = R.T @ R / len(R) + .01 * torch.eye(r, dtype=DT)
                stack = R.reshape(n, d, r)
                A = (stack @ torch.linalg.inv(metric) @ stack.transpose(1, 2)).mean(0)
                a, U = torch.linalg.eigh(A)
                cc = U.T @ C @ U
                p = cc.diagonal()
                self.assertTrue(torch.allclose(cc, torch.diag(p), atol=1e-8))
                free = p > floor + 1e-8
                if free.any():
                    mu = a[free] / p[free].square()
                    self.assertTrue(torch.allclose(mu, mu.mean().expand_as(mu)))
                    self.assertTrue((a[~free] <= floor**2 * mu.mean()+1e-8).all())
                metric_ratio = (A @ torch.linalg.inv(C)).trace() / A.trace()
                self.assertAlmostEqual(float(metric_ratio), law.trace_ratio)
                self.assertLessEqual(law.trace_ratio, 1.+1e-9)

    def test_rank_one(self):
        law = match_covariance(torch.tensor([[1.], [0.], [0.], [0.]], dtype=DT), 1)
        self.assertAlmostEqual(law.trace_ratio, 1/3.25)
        self.assertEqual(match_covariance(torch.zeros(5, 2), 1).trace_ratio, 1.)
        with self.assertRaises(ValueError):
            match_covariance(torch.zeros(5, 2), 2)


class TestBlock(unittest.TestCase):
    def test_complete_trajectories(self):
        rew = torch.tensor([1., 2., 4., 7., 1.], dtype=DT)
        lengths, ep = torch.tensor([2, 1, 3, 2, 1]), torch.tensor([4, 4, 4, 9, 9])
        G, w = returns_and_weights(rew, lengths, ep, gamma=.5)
        self.assertEqual(G.tolist(), [2., 4., 4., 7.25, 1.])
        self.assertEqual(w.tolist(), [1., .25, .125, 1., .25])
        G, w = returns_and_weights(rew, lengths, ep, gamma=0.)
        self.assertTrue(torch.equal(rew, G))
        self.assertEqual(w.tolist(), [1., 0., 0., 1., 0.])
        with self.assertRaises(ValueError):
            returns_and_weights(rew, lengths, -ep)

    def test_exact_score_conditional_gaussian(self):
        # Symmetric cubature integrates any degree-2 polynomial exactly.
        # For y=b^T u, E[y R^T C^-1/2 eps / sigma] == R^T b.
        R = torch.tensor([[1., 2.], [-.2, .7], [.1, -.5]], dtype=DT)
        b = torch.tensor([-1., 2., .9], dtype=DT)
        law = match_covariance(R, 1)
        eps = torch.cat([torch.eye(3, dtype=DT), -torch.eye(3, dtype=DT)]) * math.sqrt(3.)
        sigma = .07
        advantage = (law.inject(eps) * sigma) @ b
        tape = Tape(None, torch.zeros_like(eps), eps, advantage, torch.ones_like(advantage),
                    torch.arange(6))
        _, _, _, gradient, n, _ = _solve((law.inverse @ R / sigma).expand(6, -1, -1),
                                         tape, .01)
        self.assertEqual(n, 6)
        self.assertTrue(torch.allclose(gradient, R.T @ b))

    def test_average_by_episode(self):
        tape = Tape(None, torch.zeros(3, 1, dtype=DT), torch.tensor([[1.], [-1.], [1.]], dtype=DT),
                    torch.tensor([3., 4., 5.], dtype=DT), torch.tensor([1., .25, 1.], dtype=DT),
                    torch.tensor([1,1,7]))
        _, _, _, gradient, n, _ = _solve(torch.ones(3, 1, 1, dtype=DT), tape, .01)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(float(gradient), 3.5)

    def test_two_decisions_with_early_termination(self):
        # At zero mean both success probabilities are 1/2. Two out of four
        # episodes succeed immediately. After a failed command we wait three
        # primitive steps and try a new action under a different response.
        # For each branch integrate the Gaussian score exactly by replacing
        # the innovations with E[eps | sign of the threshold test].
        sigma, gamma = .13, .83
        R = torch.tensor([[[1., .5], [-.4, .1]], [[-.3, .9], [.7, -.2]]], dtype=DT)
        b = torch.tensor([[.25, 1.], [1., -.3]], dtype=DT)
        law = match_covariance(R.reshape(-1,2), 2)
        unit = b @ law.root
        std = sigma * unit.norm(dim=1)
        z0,z1 = unit / unit.norm(dim=1,keepdim=True) * math.sqrt(2/math.pi)
        eps = torch.stack([z0,z0,-z0,z1,-z0,-z1])
        ids = torch.tensor([0,1,2,2,3,3])
        durations = torch.tensor([1,1,3,1,3,1])
        rew = torch.tensor([1.,1.,0.,1.,0.,0.],dtype=DT)
        returns, weights = returns_and_weights(rew,durations,ids,gamma)
        tape = Tape(None, torch.zeros_like(eps),eps,returns-.25,weights,ids)
        S = law.inverse @ R[[0,0,0,1,0,1]] / sigma
        _,_,_,g,n,_ = _solve(S,tape,.01)
        self.assertEqual(n,4)
        x = torch.zeros(2,dtype=DT,requires_grad=True)
        means = (b*(R@x)).sum(1)
        p0,p1 = torch.special.ndtr(means/std)
        expected_return = p0 + (1-p0)*(gamma**3)*p1
        exact = torch.autograd.grad(expected_return,x)[0]
        self.assertTrue(torch.allclose(g,exact,rtol=1e-11,atol=1e-12))

    def test_all_native_sampler_stubs(self):
        gen = torch.Generator().manual_seed(19)
        for name in ["fm", "pi0", "ddpm_x0", "ddpm_eps", "ddim_v", "ddim_eps", "one"]:
            theta, old = fixture(name, 1 if name == "one" else 4, 5, 3)
            _, fresh = fixture(name, 1 if name == "one" else 4, 5, 3, 107)
            block = prepare_block(theta, old)
            clean = fresh.full(theta)
            u, white = block.request(clean, generator=gen)
            self.assertTrue(torch.allclose((u-clean).flatten(1) @ block.law.inverse /
                                           block.settings.sigma, white.flatten(1)))
            self.assertGreater(len(block.directions), 0)
            adv = torch.tensor([-.5, .5, .5, -.5], dtype=DT)
            tape = Tape(fresh.full, clean, white, adv, torch.ones_like(adv), torch.arange(4))
            nxt, log = block.finish(tape)
            self.assertEqual(log["reason"], "accepted")
            self.assertLessEqual(log["kl"], .12+1e-7)
            self.assertLessEqual(log["action_rms"], .07*(.24/6)**.5 + 1e-7)
            self.assertGreater(float((nxt-theta).norm()), 0)
            self.assertTrue(torch.equal(theta, block.theta))
            tape.base = clean + .05
            with self.assertRaises(ValueError):
                block.finish(tape)

    def test_stop_and_reversal(self):
        theta = torch.zeros(1, dtype=DT)
        def full(p):
            return p.expand(2, 1)
        bases = torch.ones(2, 2, 1, dtype=DT)
        block = prepare_block(theta, Batch(full, full, full(theta), bases))
        eps = torch.tensor([[-1.], [1.]], dtype=DT)
        y = torch.tensor([1., 0.], dtype=DT)
        tape = Tape(full, full(theta), eps, y-loo_baseline(y), torch.ones(2, dtype=DT),
                    torch.arange(2))
        nxt, log = block.finish(tape)
        self.assertLess(float(nxt[0]), 0.)
        self.assertEqual(log["reason"], "accepted")
        tape.advantage.zero_()
        self.assertEqual(block.finish(tape)[1]["reason"], "no signal")
        blank = prepare_block(theta, Batch(full, full, full(theta), bases*0.))
        self.assertEqual(len(blank.directions), 0)
        self.assertTrue(torch.equal(blank.finish(tape)[0], theta))
        with self.assertRaises(ValueError):
            Settings(floor=0.)

    def test_backtracking_rejects_nonlocal_reversal(self):
        # Every trial scale changes the sign relative to the tangent at 0.
        theta = torch.zeros(1, dtype=DT)
        def full(p):
            return (p - 5000 * p.square()).expand(2, 1)
        bases = torch.ones(2, 2, 1, dtype=DT)
        block = prepare_block(theta, Batch(full, full, full(theta), bases))
        e = torch.tensor([1., -1.], dtype=DT)
        tape = Tape(full, full(theta), e[:,None], e, torch.ones_like(e), torch.arange(2))
        nxt, log = block.finish(tape)
        self.assertEqual(log["reason"], "screen rejected")
        self.assertEqual(log["calls"], 4)
        self.assertTrue(torch.equal(theta, nxt))


if __name__ == "__main__":
    unittest.main()
