"""CPU unit checks. No robot data, pretrained checkpoints, or external services."""

import math
import unittest

import torch

from rmpi import (Batch, choose, critic_gradients, dot, margin, plan, response,
                  rms, two_panel_solve, reachable_solve, nearest_in_sum_of_segments)

torch.set_num_threads(1)
DT = torch.float64


def identity_batch(A, theta, g, other=None):
    """Linear shared decoder: x1=p, x2=(A-I)x1+p. Its last local VJP is I."""
    I = torch.eye(len(theta), dtype=DT)
    def full(p):
        return (A - I) @ p + p
    def local(p):
        return (A - I) @ theta + p
    return Batch(full, local, full(theta), torch.stack((g, g if other is None else other)))


def fixture(kind, steps, horizon, execute, seed=42):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, dtype=DT, generator=gen)

    n, dim, pad = 4, 2, 1
    A = dim + pad
    theta = rand(A * A + A) / 20
    obs = rand(n, 1, A)
    x0 = rand(n, horizon, A) * 0.25
    innovations = rand(steps, n, horizon, A)
    # A tiny VP schedule indexed from the clean end. It is a unit test only.
    abar = torch.linspace(1.0, 0.12, steps + 1, dtype=DT)

    def transition(p, x, k):
        tau = 1.0 - k / steps
        p1, p2 = p[:A * A].reshape(A, A), p[A * A:]
        raw = torch.tanh((x + 0.12 * x.mean(1, keepdim=True)) @ p1 + p2 + 0.2 * obs + tau)
        if kind == "one":
            return raw
        if kind == "fm":
            return x + raw / steps
        if kind == "pi0":
            return x - raw / steps
        # Reconstruct x_clean, preserve the innovation tape even under JVP.
        a, b = abar[steps - k], abar[steps - k - 1]
        if kind == "ddpm_x0":
            xclean = raw
        elif kind == "ddim_v":
            xclean = a.sqrt() * x - (1.0 - a).sqrt() * raw
        else:
            xclean = (x - (1.0 - a).sqrt() * raw) / a.sqrt()
        xclean = xclean.clamp(-2.5, 2.5)
        noise = (x - a.sqrt() * xclean) / (1.0 - a).sqrt()
        sigma2 = (1.0 - b) * (1.0 - a / b) / (1.0 - a) if kind.startswith("ddpm") else 0.0 * a
        return b.sqrt() * xclean + (1.0 - b - sigma2).clamp_min(0).sqrt() * noise + sigma2.sqrt() * innovations[k]

    def trunk(p):
        x = x0
        for k in range(steps - 1):
            x = transition(p, x, k)
        return x

    def tail(p, x):
        return transition(p, x, steps - 1)[:, :execute, :dim]

    cached = trunk(theta).detach()
    def local(p):
        return tail(p, cached)
    def full(p):
        return tail(p, trunk(p))

    action = full(theta)
    target = rand(*action.shape)
    def q(a):
        q1 = -0.5 * (target - a).square().flatten(1).sum(1)
        return torch.stack([q1, 0.98 * q1])
    return theta, Batch(full, local, action, critic_gradients(action, q))


class TestResponse(unittest.TestCase):
    def test_panel_identity_can_change_per_example(self):
        # Each row is one critic, columns are two examples, D=1.
        R = torch.ones(2, 1, dtype=DT)
        d = torch.tensor([[3., -1.], [-1., 3.]], dtype=DT).unsqueeze(-1)
        c, _ = two_panel_solve(R, d)
        y = (R @ c).reshape(2, 1)
        self.assertGreater(float(margin(y, d, "batch")), 0.0)
        self.assertLess(float(margin(y, d)), 0.0)
        self.assertAlmostEqual(float(reachable_solve(R, d).norm()), 0.0)

    def test_polygon_boundary_cases(self):
        z = torch.tensor([[[1., 0.], [0., 1.]], [[-1., 0.], [0., -1.]]], dtype=DT)
        origin = torch.zeros(2, dtype=DT)
        torch.testing.assert_close(nearest_in_sum_of_segments(z), origin)
        # Origin on edge, offset segment, point, exterior.
        torch.testing.assert_close(nearest_in_sum_of_segments(z + 0.5), origin)
        col = z.clone()
        col[:, 1] = 0
        col[:, :, 1] = 1
        torch.testing.assert_close(nearest_in_sum_of_segments(col), torch.tensor([0., 1.], dtype=DT))
        point = torch.tensor([3., -2.], dtype=DT)
        torch.testing.assert_close(nearest_in_sum_of_segments(point.expand(2, 7, 2)), point)
        torch.testing.assert_close(nearest_in_sum_of_segments(z + 1.5), torch.ones(2, dtype=DT))

    def test_zonotope_against_all_corners(self):
        # A projection onto a convex polygon is characterized by the
        # variational inequality against every vertex. Also certify the
        # actual objective against an independent convex hull projection.
        import itertools
        from scipy.spatial import ConvexHull
        gen = torch.Generator().manual_seed(709)
        for n in (2, 3, 5, 8):
            for _ in range(12):
                z = torch.randn(2, n, 2, dtype=DT, generator=gen)
                z += torch.randn(2, dtype=DT, generator=gen) * 0.7
                corners = torch.stack([
                    z[list(ids), torch.arange(n)].mean(0)
                    for ids in itertools.product([0, 1], repeat=n)
                ])
                poly = ConvexHull(corners.numpy())
                if (poly.equations[:, -1] <= 0).all():
                    ref = torch.zeros(2, dtype=DT)
                else:
                    a = corners[poly.vertices]
                    edges = a.roll(1, 0) - a
                    s = (-(a * edges).sum(1) / edges.square().sum(1)).clamp(0, 1)
                    pts = a + s[:, None] * edges
                    ref = pts[pts.square().sum(1).argmin()]
                y = nearest_in_sum_of_segments(z)
                torch.testing.assert_close(y, ref, rtol=1e-8, atol=1e-10)
                self.assertGreaterEqual(float(((corners - y) @ y).min()), -1e-9)

    def test_samplewise_kkt_and_shrink(self):
        gen = torch.Generator().manual_seed(23)
        for k in (1, 2):
            for n in (1, 8, 31):
                for _ in range(16):
                    R = torch.randn(n * 3, k, dtype=DT, generator=gen)
                    R /= R.square().mean(0).sqrt()
                    g = torch.randn(2, n, 3, dtype=DT, generator=gen)
                    g += R[:, 0].reshape(n, 3) * 0.4
                    c = reachable_solve(R, g)
                    y = (R @ c).reshape(n, 3)
                    expected = dot(y, y) / 2 + 0.01 * c.square().sum()
                    torch.testing.assert_close(margin(y, g), expected, rtol=1e-7, atol=1e-10)
                    self.assertLessEqual(float(rms(y)), float(rms(g.mean(0))) + 1e-10)

    def test_near_null_param_cap(self):
        t = torch.zeros(2, dtype=DT)
        w = identity_batch(1e-8 * torch.eye(2, dtype=DT), t, torch.ones_like(t))
        prop = plan(t, w)
        self.assertGreater(float(rms(prop.step)), 1e4)
        nxt, _ = choose(t, prop, w, w)
        self.assertLessEqual(float(rms(nxt - t)), 0.0100000001)

    def test_wrong_shared_critic_sign_survives(self):
        t = torch.zeros(2, dtype=DT)
        w = identity_batch(torch.eye(2, dtype=DT), t, torch.ones_like(t))
        prop = plan(t, w)
        nxt, info = choose(t, prop, w, w)
        self.assertGreater(info["scale"], 0.0)
        self.assertLess(float(-nxt.mean()), 0.0)

    def test_rotation(self):
        A = torch.tensor([[0., -1.], [1., 0.]], dtype=DT)
        theta = torch.zeros(2, dtype=DT)
        g = torch.tensor([1., 0.], dtype=DT)
        batch = identity_batch(A, theta, g)
        one = plan(theta, batch, mode="one")
        two = plan(theta, batch)
        self.assertEqual(one.rank, 1)
        self.assertAlmostEqual(float(rms(one.predicted)), 0.0)
        self.assertEqual(two.rank, 2)
        self.assertGreater(two.predicted_margin, 0.0)
        self.assertAlmostEqual(float(rms(two.predicted)), 0.01 / 1.01)
        torch.testing.assert_close(batch.full(theta + two.step) - batch.base, two.predicted)

    def test_three_cycle_is_a_real_limit(self):
        theta = torch.zeros(3, dtype=DT)
        batch = identity_batch(torch.eye(3, dtype=DT).roll(1, dims=0), theta, torch.eye(3, dtype=DT)[0])
        self.assertEqual(plan(theta, batch).predicted_margin, 0.0)
        self.assertGreater(plan(theta, batch, mode="full").predicted_margin, 0.0)

    def test_flat_last_step(self):
        theta = torch.zeros(4, dtype=DT)
        batch = Batch(lambda p: p, lambda p: p * 0.0, theta, torch.ones(2, 4, dtype=DT))
        self.assertEqual(plan(theta, batch).rank, 0)

    def test_agreement_after_projection(self):
        # The off-axis disagreement is invisible to the deployed parameter.
        R = torch.tensor([[math.sqrt(2.)], [0.]], dtype=DT)
        goals = torch.tensor([[1., 20.], [5., -20.]], dtype=DT)
        c, w = two_panel_solve(R, goals)
        cm, _ = two_panel_solve(R, goals, average_only=True)
        self.assertAlmostEqual(w, 1.0)
        self.assertGreater(float(margin(R @ c, goals)), 0)
        self.assertLess(float(margin(R @ cm, goals)), 0)
        conflicting = torch.tensor([[1., 10.], [-2., 10.]], dtype=DT)
        self.assertAlmostEqual(float((R @ two_panel_solve(R, conflicting)[0]).norm()), 0.0)

    def test_dual_stationarity_and_zero_option(self):
        gen = torch.Generator().manual_seed(17)
        for _ in range(24):
            R = torch.randn(16, 2, generator=gen, dtype=DT)
            R = R / R.square().mean(0).sqrt()
            g = torch.randn(2, 16, generator=gen, dtype=DT)
            reg = 0.01
            c, t = two_panel_solve(R, g, reg)
            y = R @ c
            D = t * g[0] + (1 - t) * g[1]
            torch.testing.assert_close(R.T @ (D - y) / 16, reg * c)
            torch.testing.assert_close(dot(D, y), torch.min(g @ y / 16))
            self.assertGreaterEqual(float(margin(y, g)), -1e-12)
            self.assertLessEqual(float(rms(y)), float(rms(g.mean(0))) + 1e-12)

    def test_nonfinite_and_zero(self):
        t = torch.zeros(2, dtype=DT)
        for g in [t, t + math.inf, t + math.nan]:
            self.assertEqual(plan(t, identity_batch(torch.eye(2, dtype=DT), t, g)).rank, 0)

    def test_holdout_veto_and_nonlinear_halving(self):
        t = torch.zeros(2, dtype=DT)
        g = torch.ones_like(t)
        w = identity_batch(torch.eye(2, dtype=DT), t, g)
        h = identity_batch(torch.eye(2, dtype=DT), t, -g)
        p = plan(t, w)
        original = t.clone()
        nxt, info = choose(t, p, w, h)
        torch.testing.assert_close(nxt, t)
        self.assertEqual(info["scale"], 0.0)
        h.full = lambda x: x + 100 * x.square()
        h.gradients = w.gradients
        _, info = choose(t, p, w, h)
        self.assertEqual(info["scale"], 0.5)
        torch.testing.assert_close(t, original)

    def test_sampler_replay_and_tangent(self):
        for kind, k in [("fm", 5), ("pi0", 7), ("ddim_eps", 4), ("ddim_v", 4),
                        ("ddpm_x0", 5), ("ddpm_eps", 5), ("one", 1)]:
            for H, h in [(1, 1), (6, 2), (6, 6)]:
                with self.subTest(sampler=kind, K=k, H=H, h=h):
                    theta, w = fixture(kind, k, H, h)
                    self.assertEqual(w.base.shape, (4, h, 2))
                    torch.testing.assert_close(w.full(theta), w.local(theta), rtol=0, atol=0)
                    torch.testing.assert_close(w.full(theta), w.full(theta), rtol=0, atol=0)
                    d = theta / theta.norm()
                    exact = response(w.full, theta, d)
                    fd = response(w.full, theta, d, fd=1e-5)
                    torch.testing.assert_close(exact, fd, atol=2e-7, rtol=2e-6)
                    p = plan(theta, w)
                    self.assertGreaterEqual(p.predicted_margin, -1e-12)
                    self.assertGreater(p.rank, 0)
                    torch.testing.assert_close(response(w.full, theta, p.step), p.predicted)
                    fd_plan = plan(theta, w, fd=1e-5)
                    torch.testing.assert_close(p.step, fd_plan.step, rtol=1e-5, atol=1e-7)

    def test_quadratic_margin_identity(self):
        y = torch.tensor([0.01, -0.004, 0.02], dtype=DT)
        d = torch.tensor([0.015, -0.008, 0.01], dtype=DT)
        q = lambda a: -0.5 * dot(a - d, a - d)
        torch.testing.assert_close(q(y) - q(torch.zeros_like(y)), margin(y, torch.stack((d, d))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
