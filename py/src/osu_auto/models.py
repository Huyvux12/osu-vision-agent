import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

AIM_FROM_BOX = ((0.625, 0.1875), (0.625, 0.17708333))


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class SoftArgmaxAim(nn.Module):
    """Scores every stride 8 cell and aims at the attention-weighted mean of the cell centres. Context comes from the upsampled
    stride 16 map; the aux inputs (latency, keys) modulate the score features."""

    def __init__(self, c8: int, c16: int, aux: int, hidden: int = 64):
        super().__init__()
        self.mix = nn.Sequential(ConvBlock(c8 + c16, hidden, 1), ConvBlock(hidden, hidden, 1))
        self.film = nn.Linear(aux, hidden * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.score = nn.Conv2d(hidden, 1, 1)
        self.temp = nn.Parameter(torch.ones(()))

    def forward(self, s8: torch.Tensor, s16: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.mix(torch.cat([s8, F.interpolate(s16, size=s8.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        film = self.film(aux)
        scale, shift = film[:, : film.shape[1] // 2], film[:, film.shape[1] // 2 :]
        h = torch.relu(h * (1 + scale[:, :, None, None]) + shift[:, :, None, None])
        gh, gw = s8.shape[-2:]
        logits = (self.score(h).flatten(1) * self.temp).float()
        att = logits.softmax(dim=1)
        v, u = torch.meshgrid((torch.arange(gh, device=s8.device) + 0.5) / gh, (torch.arange(gw, device=s8.device) + 0.5) / gw, indexing="ij")
        (ax, bx), (ay, by) = AIM_FROM_BOX
        x = bx + ax * (att * u.flatten()).sum(1)
        y = by + ay * (att * v.flatten()).sum(1)
        return torch.stack([x, y], dim=1), logits.view(-1, gh, gw)


class FrameNet(nn.Module):
    """Stacked grayscale frames plus 2 aux inputs (latency, unused) -> (x, y, press logit, down logit).
    x, y are in the aim encoding of targets.py. `aim_head` is "softargmax" (attention over stride 8 cells) or "mlp"."""

    def __init__(self, stack: int = 4, width: int = 32, aim_head: str = "softargmax"):
        super().__init__()
        self.stack = stack
        self.aim_head = aim_head
        self.features = nn.Sequential(
            ConvBlock(stack, width, 2),
            ConvBlock(width, width, 1),
            ConvBlock(width, width * 2, 2),
            ConvBlock(width * 2, width * 2, 1),
            ConvBlock(width * 2, width * 4, 2),
            ConvBlock(width * 4, width * 4, 1),
            ConvBlock(width * 4, width * 8, 2),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
        )
        feat = width * 8 * 12

        def mlp() -> nn.Sequential:
            return nn.Sequential(nn.Linear(feat + 2, 512), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(512, 2))

        if aim_head == "softargmax":
            self.aim = SoftArgmaxAim(width * 4, width * 8, 2)
            self.heads = nn.ModuleList([mlp()])
        else:
            self.heads = nn.ModuleList([mlp(), mlp()])

    def forward(self, frames: torch.Tensor, aux: torch.Tensor, return_logits: bool = False):
        """`return_logits` also returns the softargmax attention logits (B, 15, 20) for the heatmap loss."""
        if self.aim_head == "softargmax":
            s8 = self.features[:6](frames)
            s16 = self.features[6](s8)
            f = torch.cat([self.features[7:](s16), aux], dim=1)
            aim, logits = self.aim(s8, s16, aux)
            out = torch.cat([aim.to(f.dtype), self.heads[0](f)], dim=1)
            return (out, logits) if return_logits else out
        f = torch.cat([self.features(frames), aux], dim=1)
        return torch.cat([torch.sigmoid(self.heads[0](f)), self.heads[1](f)], dim=1)


class RepVGGBlock(nn.Module):
    """Multi-branch (3x3 + 1x1 + identity) conv block during training, fused into a single 3x3 conv for deploy."""

    def __init__(self, cin: int, cout: int, stride: int = 1, deploy: bool = False):
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.stride = stride
        self.deploy = deploy
        self.nonlinearity = nn.ReLU(inplace=True)
        if deploy:
            self.rbr_reparam = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=True)
        else:
            self.rbr_identity = nn.BatchNorm2d(cin) if (cout == cin and stride == 1) else None
            self.rbr_dense = nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(cout),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.nonlinearity(self.rbr_reparam(x))
        out = self.rbr_dense(x) + self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return self.nonlinearity(out)

    @staticmethod
    def _fuse_bn_tensor(branch: nn.Module | None, cin: int) -> tuple[torch.Tensor, torch.Tensor]:
        if branch is None:
            return torch.zeros(1), torch.zeros(1)
        if isinstance(branch, nn.Sequential):
            kernel = branch[0].weight
            bn = branch[1]
        else:
            bn = branch
            kernel = torch.zeros((cin, cin, 3, 3), dtype=bn.weight.dtype, device=bn.weight.device)
            idx = torch.arange(cin, device=bn.weight.device)
            kernel[idx, idx, 1, 1] = 1.0
        std = (bn.running_var + bn.eps).sqrt()
        t = (bn.weight / std).reshape(-1, 1, 1, 1)
        return kernel * t, bn.bias - bn.running_mean * bn.weight / std

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        k3, b3 = self._fuse_bn_tensor(self.rbr_dense, self.cin)
        k1, b1 = self._fuse_bn_tensor(self.rbr_1x1, self.cin)
        k1 = F.pad(k1, [1, 1, 1, 1])
        if self.rbr_identity is not None:
            kid, bid = self._fuse_bn_tensor(self.rbr_identity, self.cin)
        else:
            kid, bid = 0, 0
        return k3 + k1 + kid, b3 + b1 + bid

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(self.cin, self.cout, 3, stride=self.stride, padding=1, bias=True).to(
            device=kernel.device, dtype=kernel.dtype
        )
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        for name in ("rbr_dense", "rbr_1x1", "rbr_identity"):
            if hasattr(self, name):
                delattr(self, name)
        self.deploy = True


class GlobalContext2D(nn.Module):
    """Pre-LN Multi-Head Self-Attention over stride-16 spatial tokens (8x10 = 80 tokens)."""

    def __init__(self, dim: int = 192, heads: int = 4, hw: tuple[int, int] = (8, 10), mlp_dim: int = 256):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.hw = hw
        self.pos = nn.Parameter(torch.zeros(1, hw[0] * hw[1], dim))
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pos = self.pos
        if (h, w) != self.hw:
            p2d = pos.transpose(1, 2).reshape(1, c, self.hw[0], self.hw[1])
            pos = F.interpolate(p2d, size=(h, w), mode="bilinear", align_corners=False).flatten(2).transpose(1, 2)
        tok = x.flatten(2).transpose(1, 2) + pos.to(x.dtype)
        qkv = self.qkv(self.norm1(tok)).reshape(b, h * w, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).float().softmax(dim=-1).to(q.dtype)
        tok = tok + self.proj(torch.matmul(attn, v).transpose(1, 2).reshape(b, h * w, c))
        tok = tok + self.mlp(self.norm2(tok))
        return tok.transpose(1, 2).reshape(b, c, h, w)


class FrameNetV5(nn.Module):
    """Tier 1 RepVGG + CoordConv + Temporal-Diff + GlobalContext2D + FPN stride-4 sub-pixel SoftArgmax + Attention-Pooled Click Head."""

    def __init__(self, stack: int = 6, width: int = 32, deploy: bool = False):
        super().__init__()
        self.stack = stack
        self.width = width
        self.aim_head = "softargmax"
        self.has_diff = stack >= 4
        in_ch = stack + (3 if self.has_diff else 0) + 2

        if self.has_diff:
            dw = torch.zeros(3, stack, 1, 1)
            dw[0, -1, 0, 0] = 1.0
            dw[0, -2, 0, 0] = -1.0
            dw[1, -1, 0, 0] = 1.0
            dw[1, max(0, stack - 4), 0, 0] = -1.0
            dw[2, -1, 0, 0] = 1.0
            dw[2, 0, 0, 0] = -1.0
            self.register_buffer("_diff_w", dw, persistent=False)

        ys = torch.linspace(-1.0, 1.0, 120)
        xs = torch.linspace(-1.0, 1.0, 160)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("_coord", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        gv, gu = torch.meshgrid(
            (torch.arange(30, dtype=torch.float32) + 0.5) / 30.0,
            (torch.arange(40, dtype=torch.float32) + 0.5) / 40.0,
            indexing="ij",
        )
        self.register_buffer("_u_grid", gu.reshape(1, -1), persistent=False)
        self.register_buffer("_v_grid", gv.reshape(1, -1), persistent=False)

        c1, c2, c3, c4 = width, width * 2, width * 4, width * 6
        self.stage1 = nn.Sequential(RepVGGBlock(in_ch, c1, 2, deploy), RepVGGBlock(c1, c1, 1, deploy))
        self.stage2 = nn.Sequential(RepVGGBlock(c1, c2, 2, deploy), RepVGGBlock(c2, c2, 1, deploy))
        self.stage3 = nn.Sequential(RepVGGBlock(c2, c3, 2, deploy), RepVGGBlock(c3, c3, 1, deploy))
        self.stage4 = RepVGGBlock(c3, c4, 2, deploy)
        self.ctx = GlobalContext2D(c4, heads=4, hw=(8, 10), mlp_dim=256)

        c_fpn = (width * 3) // 2
        self.lat16 = nn.Conv2d(c4, c_fpn, 1)
        self.lat8 = nn.Conv2d(c3, c_fpn, 1)
        self.fpn8 = RepVGGBlock(c_fpn, c_fpn, 1, deploy)
        self.lat4 = nn.Conv2d(c2, c_fpn, 1)
        self.film = nn.Linear(2, c_fpn * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.refine4 = RepVGGBlock(c_fpn, c_fpn, 1, deploy)
        self.score = nn.Conv2d(c_fpn, 1, 1)
        self.offset = nn.Conv2d(c_fpn, 2, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.temp = nn.Parameter(torch.ones(()))

        click_in = c_fpn + c_fpn + c4 * 2 + 2 + 1 + 1 + 2
        self.click_head = nn.Sequential(
            nn.Linear(click_in, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, RepVGGBlock):
                m.switch_to_deploy()

    def forward(self, frames: torch.Tensor, aux: torch.Tensor, return_logits: bool = False):
        b, _, h, w = frames.shape
        coord = self._coord
        if coord.shape[2] != h or coord.shape[3] != w:
            coord = F.interpolate(coord, size=(h, w), mode="bilinear", align_corners=False)
        coord = coord.to(dtype=frames.dtype).expand(b, -1, -1, -1)
        if self.has_diff:
            diffs = F.conv2d(frames, self._diff_w.to(dtype=frames.dtype))
            x = torch.cat([frames, diffs, coord], dim=1)
        else:
            x = torch.cat([frames, coord], dim=1)

        s2 = self.stage1(x)
        s4 = self.stage2(s2)
        s8 = self.stage3(s4)
        p16 = self.ctx(self.stage4(s8))

        p8 = self.fpn8(self.lat8(s8) + F.interpolate(self.lat16(p16), size=s8.shape[-2:], mode="bilinear", align_corners=False))
        p4_in = self.lat4(s4) + F.interpolate(p8, size=s4.shape[-2:], mode="bilinear", align_corners=False)

        film = self.film(aux)
        scale, shift = film[:, : film.shape[1] // 2], film[:, film.shape[1] // 2 :]
        h4 = self.refine4(torch.relu(p4_in * (1 + scale[:, :, None, None]) + shift[:, :, None, None]))

        gh, gw = h4.shape[-2:]
        logits = (self.score(h4).flatten(1) * self.temp).float()
        att = logits.softmax(dim=1)
        off = torch.tanh(self.offset(h4).float())
        if gh == 30 and gw == 40:
            u_base, v_base = self._u_grid, self._v_grid
        else:
            vg, ug = torch.meshgrid(
                (torch.arange(gh, device=h4.device, dtype=torch.float32) + 0.5) / gh,
                (torch.arange(gw, device=h4.device, dtype=torch.float32) + 0.5) / gw,
                indexing="ij",
            )
            u_base, v_base = ug.reshape(1, -1), vg.reshape(1, -1)
        u_eff = u_base + off[:, 0].flatten(1) / gw
        v_eff = v_base + off[:, 1].flatten(1) / gh
        (ax, bx), (ay, by) = AIM_FROM_BOX
        aim = torch.stack([bx + ax * (att * u_eff).sum(1), by + ay * (att * v_eff).sum(1)], dim=1)

        f_att4 = torch.bmm(h4.float().flatten(2), att.unsqueeze(2)).squeeze(2)
        att8 = (F.avg_pool2d(att.view(-1, 1, gh, gw), 2) * 4.0).flatten(1)
        f_att8 = torch.bmm(p8.float().flatten(2), att8.unsqueeze(2)).squeeze(2)
        p16_f = p16.float()
        f_avg = p16_f.mean(dim=(2, 3))
        f_max = p16_f.amax(dim=(2, 3))
        att_max = att.max(dim=1, keepdim=True).values
        att_conc = (att * att).sum(dim=1, keepdim=True)

        click_feat = torch.cat([f_att4, f_att8, f_avg, f_max, aim, att_max, att_conc, aux.float()], dim=1)
        click_logits = self.click_head(click_feat)
        out = torch.cat([aim, click_logits], dim=1)
        return (out, logits.view(-1, gh, gw)) if return_logits else out


def build_model(arch: str = "v4", stack: int = 4, width: int = 32, aim_head: str = "softargmax", deploy: bool = False) -> nn.Module:
    if arch == "v5":
        return FrameNetV5(stack=stack, width=width, deploy=deploy)
    if arch == "v4":
        return FrameNet(stack=stack, width=width, aim_head=aim_head)
    raise ValueError(f"unknown model arch: {arch!r}")


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu", deploy: bool = False) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    arch = ck.get("arch", "v4")
    model = build_model(arch=arch, stack=ck["stack"], width=ck["width"], aim_head=ck.get("aim_head", "mlp"), deploy=ck.get("deployed", False))
    model.load_state_dict(ck["model"])
    if deploy and hasattr(model, "switch_to_deploy"):
        model.switch_to_deploy()
    return model.to(device).eval(), ck
