import numpy as np
import torch
from torch import nn
from torch.nn import init


class CoordinateAttention(nn.Module):
    """Coordinate Attention for lightweight spatial-position-aware channel attention."""

    def __init__(self, channel=512, reduction=32, inplace=True):
        super().__init__()
        hidden = max(8, channel // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channel, hidden, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.relu = nn.ReLU6(inplace=inplace)
        self.conv_h = nn.Conv2d(hidden, channel, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(hidden, channel, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        _, _, h, w = x.size()

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.bn1(self.conv1(y))
        y = y * self.relu(y + 3) / 6

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        attention_h = self.conv_h(x_h).sigmoid()
        attention_w = self.conv_w(x_w).sigmoid()
        return identity * attention_h * attention_w


class EfficientMultiScaleAttention(nn.Module):
    """Efficient Multi-Scale Attention with grouped cross-spatial interaction."""

    def __init__(self, channel=512, factor=8):
        super().__init__()
        groups = min(factor, channel)
        while channel % groups != 0 and groups > 1:
            groups -= 1
        self.groups = groups
        self.group_channels = channel // groups

        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(self.group_channels, self.group_channels)
        self.conv1x1 = nn.Conv2d(self.group_channels, self.group_channels, kernel_size=1)
        self.conv3x3 = nn.Conv2d(self.group_channels, self.group_channels, kernel_size=3, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        grouped = x.reshape(b * self.groups, self.group_channels, h, w)

        x_h = self.pool_h(grouped)
        x_w = self.pool_w(grouped).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(grouped * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(grouped)

        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, self.group_channels, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, self.group_channels, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (grouped * weights.sigmoid()).reshape(b, c, h, w)


class EfficientChannelAttention(nn.Module):
    """Efficient Channel Attention for lightweight channel recalibration."""

    def __init__(self, channel=512, k_size=3):
        super().__init__()
        if k_size % 2 == 0:
            raise ValueError("ECA kernel size must be odd.")
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y.expand_as(x)


class SimpleAttentionModule(nn.Module):
    """Simple parameter-free attention module for spatial neuron importance."""

    def __init__(self, channel=512, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        n = h * w - 1
        if n <= 0:
            return x
        x_minus_mu_square = (x - x.mean(dim=(2, 3), keepdim=True)).pow(2)
        denominator = 4 * (x_minus_mu_square.sum(dim=(2, 3), keepdim=True) / n + self.e_lambda)
        attention = x_minus_mu_square / denominator + 0.5
        return x * self.sigmoid(attention)


class ParallelPolarizedSelfAttention(nn.Module):

    def __init__(self, channel=512):
        super().__init__()
        self.ch_wv=nn.Conv2d(channel,channel//2,kernel_size=(1,1))
        self.ch_wq=nn.Conv2d(channel,1,kernel_size=(1,1))
        self.softmax_channel=nn.Softmax(1)
        self.softmax_spatial=nn.Softmax(-1)
        self.ch_wz=nn.Conv2d(channel//2,channel,kernel_size=(1,1))
        self.ln=nn.LayerNorm(channel)
        self.sigmoid=nn.Sigmoid()
        self.sp_wv=nn.Conv2d(channel,channel//2,kernel_size=(1,1))
        self.sp_wq=nn.Conv2d(channel,channel//2,kernel_size=(1,1))
        self.agp=nn.AdaptiveAvgPool2d((1,1))

    def forward(self, x):
        if hasattr(self, "channel_pool") and hasattr(self, "channel_mlp") and hasattr(self, "spatial_conv"):
            channel_weight = self.channel_mlp(self.channel_pool(x))
            spatial_weight = self.spatial_conv(x)
            return x * channel_weight + x * spatial_weight

        b, c, h, w = x.size()
        #print("attention", x.shape)
        #Channel-only Self-Attention
        channel_wv=self.ch_wv(x) #bs,c//2,h,w
        channel_wq=self.ch_wq(x) #bs,1,h,w
        channel_wv=channel_wv.reshape(b,c//2,-1) #bs,c//2,h*w
        channel_wq=channel_wq.reshape(b,-1,1) #bs,h*w,1
        channel_wq=self.softmax_channel(channel_wq)
        channel_wz=torch.matmul(channel_wv,channel_wq).unsqueeze(-1) #bs,c//2,1,1
        channel_weight=self.sigmoid(self.ln(self.ch_wz(channel_wz).reshape(b,c,1).permute(0,2,1))).permute(0,2,1).reshape(b,c,1,1) #bs,c,1,1
        # channel_out=channel_weight*x

        #Spatial-only Self-Attention
        spatial_wv=self.sp_wv(x) #bs,c//2,h,w
        spatial_wq=self.sp_wq(x) #bs,c//2,h,w
        spatial_wq=self.agp(spatial_wq) #bs,c//2,1,1
        spatial_wv=spatial_wv.reshape(b,c//2,-1) #bs,c//2,h*w
        spatial_wq=spatial_wq.permute(0,2,3,1).reshape(b,1,c//2) #bs,1,c//2
        spatial_wq=self.softmax_spatial(spatial_wq)
        spatial_wz=torch.matmul(spatial_wq,spatial_wv) #bs,1,h*w
        spatial_weight=self.sigmoid(spatial_wz.reshape(b,1,h,w)) #bs,1,h,w
        #spatial_out=spatial_weight*x
        out = channel_weight + spatial_weight + x
        return out

if __name__ == '__main__':
    input=torch.randn(1,512,7,7)
    psa = EfficientMultiScaleAttention(channel=512)
    output = psa(input)
    print(output.shape)
