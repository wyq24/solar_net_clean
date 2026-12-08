import torch
from torch import nn
from torch.nn import functional as F
class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_p):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_p),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_p)
        )

    def forward(self, x):
        return self.layers(x)

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class EnhancedConvBlock(nn.Module):
    """
    Enhanced version of the original ConvBlock with residual connection
    """
    def __init__(self, in_chans, out_chans, drop_prob):
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.drop_prob = drop_prob

        # Main convolution path - same as original
        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(drop_prob)
        )

        # Add residual connection only if channels match
        self.use_residual = (in_chans == out_chans)

    def forward(self, x):
        out = self.layers(x)
        if self.use_residual:
            out = out + x
        return out

class EnhancedTransposeConvBlock(nn.Module):
    """
    Same as original TransposeConvBlock
    this may cause the stripe effect, move to UpsampleBlock for now
    """
    def __init__(self, in_chans, out_chans):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, input):
        return self.layers(input)

class UpsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.op = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): return self.op(x)


#class EnhancedUnetModel(nn.Module):
class UnetModel(nn.Module):
    """
    Enhanced U-Net that maintains exact compatibility with original UNet
    while adding attention and better gradient flow.
    """

    def __init__(self, in_chans, out_chans, chans, num_pool_layers, drop_prob):
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob

        # Encoder path - using enhanced conv blocks
        self.down_sample_layers = nn.ModuleList([EnhancedConvBlock(in_chans, chans, drop_prob)])
        ch = chans
        for i in range(num_pool_layers - 1):
            self.down_sample_layers.append(EnhancedConvBlock(ch, ch * 2, drop_prob))
            ch *= 2

        # Bottleneck
        self.conv = EnhancedConvBlock(ch, ch * 2, drop_prob)

        # Decoder path
        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()
        self.attention_gates = nn.ModuleList()

        for i in range(num_pool_layers - 1):
            #self.up_transpose_conv.append(EnhancedTransposeConvBlock(ch * 2, ch))
            self.up_transpose_conv.append(UpsampleBlock(ch * 2, ch))
            self.attention_gates.append(AttentionGate(ch, ch, ch // 2))
            self.up_conv.append(EnhancedConvBlock(ch * 2, ch, drop_prob))
            ch //= 2

        # Final layer
        #self.up_transpose_conv.append(EnhancedTransposeConvBlock(ch * 2, ch))
        self.up_transpose_conv.append(UpsampleBlock(ch * 2, ch))
        self.attention_gates.append(AttentionGate(ch, ch, max(ch // 2, 1)))
        self.up_conv.append(
            nn.Sequential(
                EnhancedConvBlock(ch * 2, ch, drop_prob),
                nn.Conv2d(ch, self.out_chans, kernel_size=1, stride=1),
            )
        )

    def forward(self, input):
        """
        Args:
            input (torch.Tensor): Input tensor of shape [batch_size, self.in_chans, height, width]

        Returns:
            (torch.Tensor): Output tensor of shape [batch_size, self.out_chans, height, width]
        """
        stack = []
        output = input

        # Apply down-sampling layers
        for i, layer in enumerate(self.down_sample_layers):
            output = layer(output)
            stack.append(output)
            output = F.avg_pool2d(output, kernel_size=2, stride=2, padding=0)

        output = self.conv(output)

        # Apply up-sampling layers
        for transpose_conv, attn_gate, conv in zip(self.up_transpose_conv, self.attention_gates, self.up_conv):
            downsample_layer = stack.pop()
            output = transpose_conv(output)

            # Reflect pad on the right/bottom if needed to handle odd input dimensions
            # !!!may cause stripe
            # padding = [0, 0, 0, 0]
            # if output.shape[-1] != downsample_layer.shape[-1]:
            #     padding[1] = 1  # Padding right
            # if output.shape[-2] != downsample_layer.shape[-2]:
            #     padding[3] = 1  # Padding bottom
            # if sum(padding) != 0:
            #     output = F.pad(output, padding, "reflect")

            # after upsample:
            dh = downsample_layer.shape[-2] - output.shape[-2]
            dw = downsample_layer.shape[-1] - output.shape[-1]
            pad = [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2]  # left,right,top,bottom
            if any(p > 0 for p in pad):
                output = F.pad(output, pad, mode="reflect")

            # Apply attention to skip connection
            downsample_layer = attn_gate(output, downsample_layer)

            output = torch.cat([output, downsample_layer], dim=1)
            output = conv(output)

        return output