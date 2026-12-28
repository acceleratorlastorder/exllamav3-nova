"""Full-size synthetic GDP projections, slots and scratch buffers for the CUDA checks."""
import torch
from exllamav3.ext import exllamav3_ext as ext


device = torch.device("cuda:0")
bf, fp, half = torch.bfloat16, torch.float32, torch.float16
widths = (3072, 9216, 4608, 1536)
conv_dim = sum(widths[:3])


def buffer(*shape, dtype=fp):
    return torch.empty(shape, dtype=dtype, device=device)


def ptr(items):
    return torch.tensor(items, dtype=torch.long, device=device)


def ints(items):
    return torch.tensor(items, dtype=torch.int, device=device)


def linear(k, n):
    codes = torch.randint(-32768, 32768, (k // 16, n // 16, 96), dtype=torch.int16, device=device)
    suh = buffer(k, dtype=half).normal_().sign_()
    svh = buffer(n, dtype=half).normal_().sign_().mul_(0.03125)
    bc = ext.BC_LinearEXL3(codes, suh, svh, 6, None, False, True, buffer(1, k, dtype=half))
    return bc, codes, suh, svh


class GDPFixture:
    def __init__(self, *, adapter=False, reordered=False):
        torch.manual_seed(8091)
        self.guards = []
        self.slices = [(j, i) for j, n in enumerate(widths) for i in range(0, n, 1536)]
        if reordered:
            # A valid bundle outside the canonical layout accepted by GDN5.
            self.slices.reverse()
        # Retain the underlying tensors for the lifetime of the pointer tables.
        self.projections = [linear(3072, n) for n in widths]
        self.output = linear(1536, 3072)
        self.bcs = [p[0] for p in self.projections]
        if adapter:
            self.bcs[0].set_lora(buffer(8, 3072, dtype=half).normal_(std=0.05),
                                 buffer(8, 3072, dtype=half).normal_(std=0.05))
        # Each 16-column group consists of 96 packed int16 words.
        proj = self.projections
        self.trellis = ptr([proj[j][1].data_ptr() + 12 * i for j, i in self.slices])
        self.suh = ptr([p[2].data_ptr() for p in proj])
        self.svh = ptr([proj[j][3].data_ptr() + 2 * i for j, i in self.slices])
        self.meta = torch.tensor([[j, i, 1536, widths[j], j] for j, i in self.slices],
                                 dtype=torch.int).T.contiguous()
        self.weight = buffer(conv_dim, 4, dtype=bf).normal_()
        self.ba = buffer(96, 3072, dtype=half).normal_(std=0.01)
        self.bp = ext.BC_LinearFP16(self.ba[:72].T.contiguous(), None)
        self.ap = ext.BC_LinearFP16(self.ba[72:].T.contiguous(), None)
        self.norm = ext.BC_GatedRMSNorm(buffer(64).fill_(1), 1e-6, 0.0, 1)

    def layer(self, bias=None):
        layer = ext.BC_GatedDeltaNetSplit(
            *self.bcs, self.output[0], self.ba, None, self.bp, self.ap,
            buffer(24, dtype=bf).zero_(), buffer(24).zero_(), 24, 24, 128, 64, 3,
            False, 0., self.weight, bias, self.norm, 1.)
        layer.set_qkvz_bundle(self.trellis, self.suh, self.svh, self.meta, 6., False, True)
        return layer

    def guarded(self, *shape, dtype=fp):
        size = torch.Size(shape).numel()
        buf = buffer(size + 512, dtype=dtype).fill_(-51)
        self.guards.append(buf)
        return buf[256:-256].view(shape)

    def check_guards(self):
        for buf in self.guards:
            assert (buf[:256] == -51).all() and (buf[-256:] == -51).all()
        self.guards.clear()
