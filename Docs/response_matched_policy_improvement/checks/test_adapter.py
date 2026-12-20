"""A tiny functional module, observation slice and stateful step checks."""
import unittest

import torch
from torch import nn
from rmpi import response, vjp
from sampler_adapter import ActionView, Sampler, euler_sampler, functional_parameters
from policy_update import prepare_block
from calibrated import Tape


class Adapter(unittest.TestCase):
    def test_time_and_active_coordinates(self):
        gen = torch.Generator().manual_seed(81)
        z = torch.randn(2, 6, 4, generator=gen, dtype=torch.float64)
        select = ActionView(1, 3, (2,0))
        p = torch.tensor([.2], dtype=torch.float64)
        for begin, end in [(1., 0.), (0., 1.)]:
            sampler = euler_sampler(z, torch.linspace(begin, end, 5, dtype=p.dtype),
                                    lambda p,x,t: p.expand_as(x), select)
            expected = (z + (end-begin) * p)[:,1:4,[2,0]]
            self.assertTrue(torch.allclose(sampler.full(p), expected))
            tangent = response(sampler.full, p, torch.ones_like(p))
            self.assertTrue(torch.allclose(tangent, torch.full_like(expected, end-begin)))
        with self.assertRaises(ValueError):
            ActionView(0, 3, (0,0))(z)

    def test_functional_update_keeps_original_network(self):
        torch.manual_seed(91)
        module = nn.Sequential(nn.Linear(4,7), nn.Tanh(), nn.Linear(7,4)).double().eval()
        p, fn = functional_parameters(module, ("2.weight","2.bias"))
        original = {k:v.clone() for k,v in module.state_dict().items()}

        def make():
            z = torch.randn(4,6,4,dtype=p.dtype)
            v = lambda p,x,t: fn(p,x) + .1*t
            return euler_sampler(z, torch.linspace(1.,0.,5,dtype=p.dtype), v, ActionView(0,2,(0,1)))
        old_sampler, fresh_sampler = make(), make()
        def critic(a):
            y = -a.square().flatten(1).sum(1)
            return torch.stack([y, .9*y])
        old = old_sampler.batch(p,critic)
        block = prepare_block(p,old)
        b = fresh_sampler.full(block.theta)
        _, eps = block.request(b)
        adv = torch.tensor([1.,-1.,-1.,1.], dtype=p.dtype)
        tape = Tape(fresh_sampler.full, b, eps, adv, torch.ones_like(adv), torch.arange(4))
        nxt, log = block.finish(tape)
        self.assertEqual(log["reason"], "accepted")
        self.assertFalse(torch.equal(nxt,p))
        self.assertTrue(all(torch.equal(v, original[k]) for k,v in module.state_dict().items()))

    def test_fixed_innovations_and_history(self):
        # A generic multistep transition. History is frozen only in local.
        torch.manual_seed(22)
        z = torch.randn(6,4,3,dtype=torch.float64)
        xi = torch.randn(4,*z.shape,dtype=z.dtype)
        theta = torch.tensor([.03,-.08],dtype=z.dtype)

        def step(p, state, k):
            x, history = state
            pred = p[0]*x+p[1]*x.mean(1,keepdim=True)
            return (x + .4*pred + .1*history + .02*xi[k],pred)
        sampler = Sampler((z,torch.zeros_like(z)),4,step,ActionView(1,2,(0,2)))
        critic = lambda a: torch.stack([a.flatten(1).sum(1)]*2)
        old = sampler.batch(theta,critic)
        self.assertTrue(torch.equal(old.base,old.full(theta)))
        d = torch.ones_like(old.base)
        self.assertFalse(torch.allclose(vjp(old.full,theta,d),vjp(old.local,theta,d)))
        v = torch.tensor([.6,.8],dtype=z.dtype)
        self.assertTrue(torch.allclose(response(old.full,theta,v),response(old.full,theta,v,1e-5)))


if __name__ == "__main__":
    unittest.main()
