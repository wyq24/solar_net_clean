import torch
from torch import nn
from torch.nn import functional as F


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class UpsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.op = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.op(x)


class WideActResBlock(nn.Module):
    """
    Lightweight WDSR-style residual block adapted to match the old U-Net numerics:
    - no image_mean shifting
    - InstanceNorm2d like the old U-Net
    - LeakyReLU + Dropout2d like the old U-Net
    - residual scaling to keep outputs small/stable in the R2D2 series loop
    """

    def __init__(self, channels, drop_prob, width_multiplier=2, res_scale=0.1):
        super().__init__()
        hidden = max(channels * width_multiplier, channels)
        self.res_scale = float(res_scale)
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, padding=0, bias=False),
            nn.InstanceNorm2d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(hidden, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(drop_prob),
        )

    def forward(self, x):
        return x + self.res_scale * self.body(x)


class WDSRConvBlock(nn.Module):
    """
    Drop-in replacement for the old EnhancedConvBlock:
    same input/output behavior, same normalization family, but with a small WDSR-style body.
    """

    def __init__(self, in_chans, out_chans, drop_prob, num_res_blocks=2, width_multiplier=2, res_scale=0.1):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.drop_prob = drop_prob
        self.use_residual = (in_chans == out_chans)

        self.entry = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_prob),
        )

        self.body = nn.Sequential(
            *[
                WideActResBlock(
                    out_chans,
                    drop_prob=drop_prob,
                    width_multiplier=width_multiplier,
                    res_scale=res_scale,
                )
                for _ in range(num_res_blocks)
            ]
        )

        self.exit = nn.Sequential(
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_prob),
        )

    def forward(self, x):
        out = self.entry(x)
        out = self.body(out)
        out = self.exit(out)
        if self.use_residual:
            out = out + x
        return out


class UnetModel(nn.Module):
    """
    U-WDSR style U-Net with the SAME constructor and I/O behavior as unet_model.UnetModel.

    Compatibility goals:
    - same class name: UnetModel
    - same constructor signature used elsewhere in the repo
    - same tensor I/O shape behavior
    - same normalization family as the old U-Net (InstanceNorm2d)
    - no hard-coded image mean shifting
    - no output scaling in forward()

    The only architectural change is inside each conv block: a lightweight WDSR-style
    wide-activation residual body replaces the plain two-conv body.
    """

    def __init__(self, in_chans, out_chans, chans, num_pool_layers, drop_prob):
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        # Keep this moderate so VRAM stays closer to the old U-Net.
        num_res_blocks = 2
        width_multiplier = 2
        res_scale = 0.1

        self.down_sample_layers = nn.ModuleList([
            WDSRConvBlock(in_chans, chans, drop_prob, num_res_blocks, width_multiplier, res_scale)
        ])
        ch = chans
        for _ in range(num_pool_layers - 1):
            self.down_sample_layers.append(
                WDSRConvBlock(ch, ch * 2, drop_prob, num_res_blocks, width_multiplier, res_scale)
            )
            ch *= 2

        self.conv = WDSRConvBlock(ch, ch * 2, drop_prob, num_res_blocks, width_multiplier, res_scale)

        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()
        self.attention_gates = nn.ModuleList()

        for _ in range(num_pool_layers - 1):
            self.up_transpose_conv.append(UpsampleBlock(ch * 2, ch))
            self.attention_gates.append(AttentionGate(ch, ch, max(ch // 2, 1)))
            self.up_conv.append(
                WDSRConvBlock(ch * 2, ch, drop_prob, num_res_blocks, width_multiplier, res_scale)
            )
            ch //= 2

        self.up_transpose_conv.append(UpsampleBlock(ch * 2, ch))
        self.attention_gates.append(AttentionGate(ch, ch, max(ch // 2, 1)))
        self.final_block = WDSRConvBlock(ch * 2, ch, drop_prob, num_res_blocks, width_multiplier, res_scale)
        self.final_conv = nn.Conv2d(ch, out_chans, kernel_size=1, stride=1)

        # Small final head init helps the model start as a gentle correction module in the R2D2 series.
        nn.init.normal_(self.final_conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.final_conv.bias)

    def forward(self, input):
        stack = []
        output = input

        for layer in self.down_sample_layers:
            output = layer(output)
            stack.append(output)
            output = F.avg_pool2d(output, kernel_size=2, stride=2, padding=0)

        output = self.conv(output)

        for transpose_conv, attn_gate, conv in zip(self.up_transpose_conv[:-1], self.attention_gates[:-1], self.up_conv):
            downsample_layer = stack.pop()
            output = transpose_conv(output)

            dh = downsample_layer.shape[-2] - output.shape[-2]
            dw = downsample_layer.shape[-1] - output.shape[-1]
            pad = [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2]
            if any(p > 0 for p in pad):
                output = F.pad(output, pad, mode="reflect")

            downsample_layer = attn_gate(output, downsample_layer)
            output = torch.cat([output, downsample_layer], dim=1)
            output = conv(output)

        # final decoder stage
        downsample_layer = stack.pop()
        output = self.up_transpose_conv[-1](output)
        dh = downsample_layer.shape[-2] - output.shape[-2]
        dw = downsample_layer.shape[-1] - output.shape[-1]
        pad = [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2]
        if any(p > 0 for p in pad):
            output = F.pad(output, pad, mode="reflect")
        downsample_layer = self.attention_gates[-1](output, downsample_layer)
        output = torch.cat([output, downsample_layer], dim=1)
        output = self.final_block(output)
        output = self.final_conv(output)

        return output
