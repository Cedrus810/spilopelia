"""S1: does torch.jit.freeze (which openmm-torch applies to every TorchForce module; `strings` shows torch::jit::freeze
in libOpenMMTorchCUDA.so) strip .detach() / torch.no_grad()? grad of (stop(x) * x).sum() is x if the stop holds and
2x if it leaks."""
import torch


class Detach(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.detach() * x).sum()


class NoGrad(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            y = x * 1.0
        return (y * x).sum()


for cls in (Detach, NoGrad):
    for dev in ("cpu", "cuda"):
        for frz in (False, True):
            m = torch.jit.script(cls()).to(dev)
            if frz:
                m = torch.jit.freeze(m.eval())
            x = torch.tensor([1.0, 2.0, 3.0], device=dev, requires_grad=True)
            g = torch.autograd.grad(m(x), x)[0]
            print(f"{cls.__name__:7s} {dev:4s} {'frozen' if frz else 'plain ':6s} grad {g.tolist()} "
                  f"-> {'stop holds' if torch.equal(g, x.detach()) else 'LEAKS'}")
