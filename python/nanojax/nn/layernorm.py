import nanojax as nj
from .module import Module


class LayerNorm(Module):
    def __init__(self, dim):
        self.weight = nj.ones([dim])
        self.bias = nj.zeros([dim])

    def forward(self, x: nj.Tensor, eps=1e-5) -> nj.Tensor:
        return nj.layer_norm(x, self.weight, self.bias, eps)
