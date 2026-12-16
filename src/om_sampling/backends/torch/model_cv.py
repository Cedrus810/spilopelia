"""model CV block (2026-12-15, TODOLIST 1215 H2; spec/cv.py "model"): a frozen TorchScript model of other CVs.

forward(s (n_cv,)) -> value (1,): model(s[args] as float32 | float64).reshape(-1)[output], back in s's dtype. The
argument and output slots are buffers (no host -> device copy per call, CUDA-Graph friendly); the model is a
submodule, so it moves with the CVSet and is frozen with it by openmm-torch. Forces come from autograd through the
model (contract: no .detach() inside the model; openmm-torch's freeze would drop it anyway).
"""
import numpy as np
import torch


def load_model(path: str) -> torch.jit.ScriptModule:
    m = torch.jit.load(path, map_location="cpu")
    m.eval()
    return m


class ModelBlock(torch.nn.Module):
    out: int
    f64: bool

    def __init__(self, model, args, out_slot: int, output: int, dtype: str):
        super().__init__()
        self.model = model
        self.register_buffer("args_t", torch.tensor(np.asarray(args, dtype=np.int64), dtype=torch.long))
        self.register_buffer("out_t", torch.tensor([int(out_slot)], dtype=torch.long))
        self.out = int(output)
        self.f64 = dtype == "float64"

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = s.index_select(0, self.args_t)
        x = x.double() if self.f64 else x.float()
        y = self.model(x).reshape(-1)
        return y[self.out].reshape(1).to(s.dtype)
