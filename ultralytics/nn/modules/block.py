# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td
from ultralytics.utils.torch_utils import fuse_conv_and_bn
import math

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock
from .MALA import AddLinearAttention,RoPE

__all__ = (
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C2fAttn",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "RepC3",
    "ResNetLayer",
    "RepNCSPELAN4",
    "ELAN1",
    "ADown",
    "AConv",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "C3k2",
    "C2fPSA",
    "C2PSA",
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "Attention",
    "PSA",
    "SCDown",
    "A2C2f",
    "C3k2CSAM",
    "C3k2DRM",
    "C3k2_MLKA",
    "C2f_MALA"
)


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):
        """
        Initializes the YOLOv8 mask Proto module with specified number of protos and masks.

        Input arguments are ch_in, number of protos, number of masks.
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """
    StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        """Initialize the SPP layer with input/output channels and specified kernel sizes for max pooling."""
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """
    HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        """Initializes a CSP Bottleneck with 1 convolution using specified input and output channels."""
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):
        """Initializes the CSP Bottleneck with configurations for 1 convolution with arguments ch_in, ch_out, number."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes a CSP Bottleneck with 2 convolutions and optional shortcut connection."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class AAttn(nn.Module):
    """Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided into.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, area: int = 1):
        """Initialize an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through the area-attention.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention.
        """
        B, C, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 1.2, area: int = 1):
        """Initialize an Area-attention block module.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        """Initialize weights using a truncated normal distribution.

        Args:
            m (nn.Module): Module to initialize.
        """
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention and feed-forward processing.
        """
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f(nn.Module):
    """Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize Area-Attention C2f module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided into.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock must be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through A2C2f layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y

class PolaLinearAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,
                 sr_ratio=1, kernel_size=5, alpha=4):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qg = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self.dwc = nn.Conv2d(self.head_dim, self.head_dim, kernel_size=kernel_size, 
                             padding=kernel_size // 2, groups=self.head_dim)

        self.power = nn.Parameter(torch.zeros(1, self.num_heads, 1, self.head_dim))
        self.alpha = alpha

        self.scale = nn.Parameter(torch.zeros(1, 1, dim))
        self.positional_encoding = nn.Parameter(torch.zeros(1, 1, dim))  # 初始化为1个位置，后面插值

        self.kernel_function = nn.ReLU()

    def forward(self, x, H, W):
        B, N, C = x.shape

        # Q 和 G
        q, g = self.qg(x).reshape(B, N, 2, C).unbind(2)

        # KV
        if self.sr_ratio > 1:
            x_ = x.transpose(1, 2).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).transpose(1, 2)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, C).permute(2, 0, 1, 3)
        else:
            kv = self.kv(x).reshape(B, -1, 2, C).permute(2, 0, 1, 3)
        k, v = kv[0], kv[1]

        n = k.shape[1]

        # 插值位置编码，使其长度匹配 N
        if self.positional_encoding.shape[1] != N:
            pos = F.interpolate(
                self.positional_encoding.transpose(1, 2), size=N, mode='linear', align_corners=False
            ).transpose(1, 2)
        else:
            pos = self.positional_encoding
        k = k + pos

        # 缩放
        scale = F.softplus(self.scale)
        q = q / scale
        k = k / scale

        # 多头
        q = q.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3).contiguous()
        k = k.reshape(B, n, self.num_heads, -1).permute(0, 2, 1, 3).contiguous()
        v = v.reshape(B, n, self.num_heads, -1).permute(0, 2, 1, 3).contiguous()

        power = 1 + self.alpha * torch.sigmoid(self.power)
        q_pos = self.kernel_function(q) ** power
        q_neg = self.kernel_function(-q) ** power
        q_sim = torch.cat([q_pos, q_neg], dim=-1)
        q_opp = torch.cat([q_neg, q_pos], dim=-1)

        k_pos = self.kernel_function(k) ** power
        k_neg = self.kernel_function(-k) ** power
        k = torch.cat([k_pos, k_neg], dim=-1)

        # V 分成两半
        if v.shape[-1] >= 2:
            v1, v2 = torch.chunk(v, 2, dim=-1)
        else:
            v1 = v2 = v

        # 正负相似性
        z = 1 / (q_sim @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
        kv_sim = (k.transpose(-2, -1) * (n ** -0.5)) @ (v1 * (n ** -0.5))
        x_sim = q_sim @ kv_sim * z

        z = 1 / (q_opp @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
        kv_opp = (k.transpose(-2, -1) * (n ** -0.5)) @ (v2 * (n ** -0.5))
        x_opp = q_opp @ kv_opp * z

        x = torch.cat([x_sim, x_opp], dim=-1)
        x = x.transpose(1, 2).reshape(B, N, C)

        # 深度可分离卷积
        v_reshaped = v.reshape(B * self.num_heads, H, W, -1).permute(0, 3, 1, 2)
        v_reshaped = self.dwc(v_reshaped)
        v_reshaped = v_reshaped.permute(0, 2, 3, 1).reshape(B, N, C)

        x = x + v_reshaped
        x = x * g
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



# 自定义最大值函数（支持多维度处理）
def custom_max(x, dim, keepdim=True):
    temp_x = x # 保留原始输入
    for i in dim: # 遍历所有需要处理的维度
        # 沿指定维度取最大值，并保留维度信息
        temp_x = torch.max(temp_x, dim=i, keepdim=True)[0]
    if not keepdim: # 如果不需要保持维度
        temp_x = temp_x.squeeze() # 压缩空维度
    return temp_x


# 位置注意力模块
class PositionalAttentionModule(nn.Module):
    def __init__(self):
        super(PositionalAttentionModule, self).__init__()
        # 使用7x7卷积核融合空间特征（输入通道为最大值和平均值的拼接）
        self.conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=(7, 7), padding=3)

    def forward(self, x):
        # B C H W
        # 沿通道和批量维度取最大值（保持维度）【B、C】
        max_x = custom_max(x, dim=(0, 1), keepdim=True)

        # 沿通道和批量维度取平均值（保持维度）
        avg_x = torch.mean(x, dim=(0, 1), keepdim=True)
        # 拼接最大值和平均值特征图（通道维度拼接）
        att = torch.cat((max_x, avg_x), dim=1)
        att = self.conv(att) # 卷积融合特征
        att = torch.sigmoid(att) # 生成注意力权重（0-1之间）

        return x * att # 应用注意力权重


# 语义注意力模块
class SemanticAttentionModule(nn.Module):
    def __init__(self, in_features, reduction_rate=16):
        super(SemanticAttentionModule, self).__init__()
        self.linear = nn.Sequential(
            nn.Linear(in_features, in_features // reduction_rate), # 降维
            nn.ReLU(), # 激活函数
            nn.Linear(in_features // reduction_rate, in_features) # 恢复维度
        )

    def forward(self, x):
        b, c, h, w = x.shape
        # 使用全局平均池化获取每个通道的代表值
        avg_x = torch.mean(x, dim=(2, 3)) # [B, C]
        max_x = torch.max(x.view(b, c, -1), dim=-1)[0] # [B, C]

        # 将最大值和平均值通过线性层处理
        avg_x_processed = self.linear(avg_x) # [B, C]
        max_x_processed = self.linear(max_x) # [B, C]

        att = torch.sigmoid(avg_x_processed + max_x_processed).unsqueeze(-1).unsqueeze(-1) # [B, C, 1, 1]
        return x * att # 应用注意力权重

class SliceAttentionModule(nn.Module):
    def __init__(self, in_features, rate=4, uncertainty=True, rank=5):
        super(SliceAttentionModule, self).__init__()
        self.uncertainty = uncertainty # 是否启用不确定性
        self.rank = rank # 低秩分解的秩

        # 基础线性层
        self.linear = nn.Sequential(
            nn.Linear(in_features, int(in_features * rate)), # 特征扩展
            nn.ReLU(), # 激活函数
            nn.Linear(int(in_features * rate), in_features) # 恢复维度
        )

        if uncertainty:
            self.non_linear = nn.ReLU() # 非线性激活
            # 均值估计层
            self.mean = nn.Linear(in_features, in_features)
            # 对角协方差估计层（使用指数确保正值）
            self.log_diag = nn.Linear(in_features, in_features)
            # 低秩因子估计层
            self.factor = nn.Linear(in_features, in_features * rank)

    def forward(self, x):
        b, c, h, w = x.shape
        # 使用全局平均池化和最大池化获取每个通道的代表值
        avg_x = torch.mean(x, dim=(2, 3)) # [B, C]
        max_x = torch.max(x.view(b, c, -1), dim=-1)[0] # [B, C]

        # 将最大值和平均值通过线性层处理
        avg_x_processed = self.linear(avg_x) # [B, C]
        max_x_processed = self.linear(max_x) # [B, C]

        att_flat = avg_x_processed + max_x_processed # [B, C]

        if self.uncertainty: # 启用不确定性建模
            temp = self.non_linear(att_flat) # [B, C]
            mean = self.mean(temp) # [B, C]
            diag = self.log_diag(temp).exp() # [B, C]
            factor = self.factor(temp) # [B, C*rank]
            factor = factor.view(b, -1, self.rank) # [B, C, rank]

            # 创建低秩多元正态分布
            # 注意：这里简化了实现，实际上需要针对每个样本和空间位置创建分布。
            # 由于复杂性，我们暂时忽略这一部分，并假设已经正确计算att。
            pass

        att = torch.sigmoid(att_flat).view(b, c, 1, 1) # [B, C, 1, 1]
        return x * att # 应用注意力权重


# 组合注意力模块（CSAM）
class CSAM(nn.Module):
    def __init__(self, num_slices, num_channels, semantic=True, positional=True, slice=True, uncertainty=True, rank=5):
        super(CSAM, self).__init__()
        self.semantic = semantic # 是否使用语义注意力
        self.positional = positional # 是否使用位置注意力
        self.slice = slice # 是否使用切片注意力

        # 根据参数初始化对应模块
        if semantic:
            self.semantic_att = SemanticAttentionModule(num_channels)
        if positional:
            self.positional_att = PositionalAttentionModule()
        if slice:
            self.slice_att = SliceAttentionModule(num_slices, uncertainty=uncertainty, rank=rank)

    def forward(self, x):
        # 依次应用各个注意力模块
        if self.semantic:
            x = self.semantic_att(x)
        if self.positional:
            x = self.positional_att(x)
        if self.slice:
            x = self.slice_att(x)
        return x

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__() # 调用父类初始化方法
        # 初始化权重参数，形状为normalized_shape，初始值为1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        # 初始化偏置参数，形状为normalized_shape，初始值为0
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps # 小常量，防止除以零
        self.data_format = data_format # 数据格式，支持"channels_last"和"channels_first"
        # 如果数据格式不是"channels_last"或"channels_first"，抛出NotImplementedError异常
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,) # 归一化形状

    def forward(self, x):
        # 如果数据格式是"channels_last"，使用F.layer_norm函数进行层归一化
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        # 如果数据格式是"channels_first"，手动实现层归一化
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True) # 计算均值
            s = (x - u).pow(2).mean(1, keepdim=True) # 计算方差
            x = (x - u) / torch.sqrt(s + self.eps) # 标准化
            x = self.weight[:, None, None] * x + self.bias[:, None, None] # 应用权重和偏置
            return x

# Multi-Scale Large Kernel Attention (MLKA)（多尺度大核注意力）
class MLKA(nn.Module):
    def __init__(self, n_feats):
        super().__init__()

        # 👇 关键：自动向上取整到能被3整除
        self.n_feats_fixed = ((n_feats + 2) // 3) * 3
        i_feats = 2 * self.n_feats_fixed

        # 如果需要扩展通道，加一个1x1卷积
        self.patch_conv = nn.Conv2d(n_feats, self.n_feats_fixed, 1, 1, 0) if self.n_feats_fixed != n_feats else nn.Identity()
        self.reverse_conv = nn.Conv2d(self.n_feats_fixed, n_feats, 1, 1, 0) if self.n_feats_fixed != n_feats else nn.Identity()

        n = self.n_feats_fixed
        self.norm = LayerNorm(n, data_format='channels_first')

        self.proj_first = nn.Sequential(nn.Conv2d(n, i_feats, 1, 1, 0))

        self.LKA3 = nn.Sequential(
            nn.Conv2d(n//3, n//3, 3, 1, 1, groups=n//3),
            nn.Conv2d(n//3, n//3, 5, 1, padding=4, groups=n//3, dilation=2),
            nn.Conv2d(n//3, n//3, 1, 1, 0))
        self.X3 = nn.Conv2d(n//3, n//3, 3, 1, 1, groups=n//3)

        self.LKA5 = nn.Sequential(
            nn.Conv2d(n//3, n//3, 5, 1, 2, groups=n//3),
            nn.Conv2d(n//3, n//3, 7, 1, padding=9, groups=n//3, dilation=3),
            nn.Conv2d(n//3, n//3, 1, 1, 0))
        self.X5 = nn.Conv2d(n//3, n//3, 5, 1, 2, groups=n//3)

        self.X7 = nn.Conv2d(n//3, n//3, 7, 1, 3, groups=n//3)
        self.LKA7 = nn.Sequential(
            nn.Conv2d(n//3, n//3, 7, 1, 3, groups=n//3),
            nn.Conv2d(n//3, n//3, 9, 1, padding=16, groups=n//3, dilation=4),
            nn.Conv2d(n//3, n//3, 1, 1, 0))

        self.proj_last = nn.Conv2d(n, n, 1, 1, 0)
        self.scale = nn.Parameter(torch.zeros((1, n, 1, 1)), requires_grad=True)

    def forward(self, x):
        shortcut = x
        # 先对齐到能被3整除
        x = self.patch_conv(x)
        x = self.norm(x)
        x = self.proj_first(x)

        a, x = torch.chunk(x, 2, dim=1)
        a_1, a_2, a_3 = torch.chunk(a, 3, dim=1)

        attn3 = self.LKA3(a_1) * self.X3(a_1)
        attn5 = self.LKA5(a_2) * self.X5(a_2)
        attn7 = self.LKA7(a_3) * self.X7(a_3)
        a = torch.cat([attn3, attn5, attn7], dim=1)

        x = self.proj_last(x * a) * self.scale
        # 还原回原始通道
        x = self.reverse_conv(x)
        return x + shortcut


class BottleneckK(nn.Module):
    def __init__(self, c1, c2, k=3, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, k, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

# -------------------------
# 核心：C3k2 嵌入 MLKA
# -------------------------
class C3k2_MLKA(nn.Module):
    def __init__(self, c1, c2, n=1, k=3, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*(BottleneckK(c_, c_, k, shortcut, g, e=1.0) for _ in range(n)))
        
        # 关键：在另一分支加入 MLKA
        self.mlka = MLKA(c_)

    def forward(self, x):
        # 分支1：原始 C3k2 大核卷积分支
        out1 = self.m(self.cv1(x))
        # 分支2：MLKA 全局大核注意力分支
        out2 = self.mlka(self.cv2(x))
        # 拼接融合
        return self.cv3(torch.cat((out1, out2), dim=1))


# 定义一个补丁嵌入类，继承自nn.Module
class PatchEmbed(nn.Module):
    def __init__(self, ):
        super().__init__()
    def forward(self, x):
        # 将输入张量展平并转置
        x = x.flatten(2).transpose(1, 2)
        return x

# 定义一个补丁取消嵌入类，继承自nn.Module
class PatchUnEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=96):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
    def forward(self, x, x_size):
        # 将输入张量转置并重塑为指定大小
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])
        return x

class ESSAttn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lnqkv = nn.Linear(dim, dim * 3)
        self.ln = nn.Linear(dim, dim)

    def forward(self, x):
        b, N, C = x.shape
        qkv = self.lnqkv(x)
        qkv = torch.split(qkv, C, 2)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # 计算均值并进行中心化处理
        a = torch.mean(q, dim=2, keepdim=True)
        q = q - a
        a = torch.mean(k, dim=2, keepdim=True)
        k = k - a
        # 计算平方和并归一化
        q2 = torch.pow(q, 2)
        q2s = torch.sum(q2, dim=2, keepdim=True)
        k2 = torch.pow(k, 2)
        k2s = torch.sum(k2, dim=2, keepdim=True)
        t1 = v
        k2 = torch.nn.functional.normalize((k2 / (k2s + 1e-7)), dim=-2)
        q2 = torch.nn.functional.normalize((q2 / (q2s + 1e-7)), dim=-1)
        # 计算注意力
        t2 = q2 @ (k2.transpose(-2, -1) @ v) / math.sqrt(N)

        attn = t1 + t2
        attn = self.ln(attn)
        return attn

    # 判断两个矩阵是否相同
    def is_same_matrix(self, m1, m2):
        rows, cols = len(m1), len(m1[0])
        for i in range(rows):
            for j in range(cols):
                if m1[i][j] != m2[i][j]:
                    return False
        return True

# 定义防御性细化模块类，继承自nn.Module
class Defensive_Refinement_Module(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.patch_unembed = PatchUnEmbed(embed_dim=dim)
        # 定义卷积序列
        self.convu = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, 1, 1, 0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(0.2),
            nn.Conv2d(dim * 2, dim * 2, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout2d(0.2),
            nn.Conv2d(dim * 2, dim, 1, 1, 0)
        )
        self.drop = nn.Dropout2d(0.2)
        self.norm = nn.LayerNorm(dim)
        self.attn = ESSAttn(dim)

    def forward(self, x):
        shortcut = x
        x_size = (x.shape[2], x.shape[3])
        x_embed = self.patch_embed(x) # (1, 64, 32, 32) ===>torch.Size([1, 1024, 64])

        x_embed = self.attn(self.norm(x_embed))
        # self.patch_unembed(x_embed, x_size) : torch.Size([1, 64, 32, 32]) ===
        x = self.drop(self.patch_unembed(x_embed, x_size))

        # 这一步不一样，值得学习
        # 拼接并通过卷积层
        x = torch.cat((x, shortcut), dim=1)
        x = self.convu(x)

        # 添加残差连接
        x = x + shortcut
        return x
    
    
class Mix(nn.Module):
    def __init__(self, m=-0.80):
        super(Mix, self).__init__()
        w = torch.nn.Parameter(torch.FloatTensor([m]), requires_grad=True)
        w = torch.nn.Parameter(w, requires_grad=True)
        self.w = w
        self.mix_block = nn.Sigmoid()

    def forward(self, fea1, fea2):
        mix_factor = self.mix_block(self.w)
        out = fea1 * mix_factor.expand_as(fea1) + fea2 * (1 - mix_factor.expand_as(fea2))
        return out

class FCAttention(nn.Module):
    def __init__(self,channel,b=1, gamma=2):
        super(FCAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)#全局平均池化
        #一维卷积
        t = int(abs((math.log(channel, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv1 = nn.Conv1d(1, 1, kernel_size=k, padding=int(k / 2), bias=False)
        self.fc = nn.Conv2d(channel, channel, 1, padding=0, bias=True)
        self.sigmoid = nn.Sigmoid()
        self.mix = Mix()


    def forward(self, input):
        x = self.avg_pool(input)
        x1 = self.conv1(x.squeeze(-1).transpose(-1, -2)).transpose(-1, -2)#(1,64,1)
        x2 = self.fc(x).squeeze(-1).transpose(-1, -2)#(1,1,64)
        out1 = torch.sum(torch.matmul(x1,x2),dim=1).unsqueeze(-1).unsqueeze(-1)#(1,64,1,1)
        #x1 = x1.transpose(-1, -2).unsqueeze(-1)
        out1 = self.sigmoid(out1)
        out2 = torch.sum(torch.matmul(x2.transpose(-1, -2),x1.transpose(-1, -2)),dim=1).unsqueeze(-1).unsqueeze(-1)

        #out2 = self.fc(x)
        out2 = self.sigmoid(out2)
        out = self.mix(out1,out2)
        out = self.conv1(out.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        out = self.sigmoid(out)

        return input*out


class C2f_FCA(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.att = FCAttention(c2)

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.att(self.cv2(torch.cat(y, 1)))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.att(self.cv2(torch.cat(y, 1)))  
    

class C3k2_FCA(C2f_FCA):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )

 
class ConvAWS2d(nn.Conv2d):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=True):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias)
        self.register_buffer('weight_gamma', torch.ones(self.out_channels, 1, 1, 1))
        self.register_buffer('weight_beta', torch.zeros(self.out_channels, 1, 1, 1))
 
    def _get_weight(self, weight):
        weight_mean = weight.mean(dim=1, keepdim=True).mean(dim=2,
                                                            keepdim=True).mean(dim=3, keepdim=True)
        weight = weight - weight_mean
        std = torch.sqrt(weight.view(weight.size(0), -1).var(dim=1) + 1e-5).view(-1, 1, 1, 1)
        weight = weight / std
        weight = self.weight_gamma * weight + self.weight_beta
        return weight
 
    def forward(self, x):
        weight = self._get_weight(self.weight)
        return super()._conv_forward(x, weight, None)
 
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.weight_gamma.data.fill_(-1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        if self.weight_gamma.data.mean() > 0:
            return
        weight = self.weight.data
        weight_mean = weight.data.mean(dim=1, keepdim=True).mean(dim=2,
                                                                 keepdim=True).mean(dim=3, keepdim=True)
        self.weight_beta.data.copy_(weight_mean)
        std = torch.sqrt(weight.view(weight.size(0), -1).var(dim=1) + 1e-5).view(-1, 1, 1, 1)
        self.weight_gamma.data.copy_(std)
 
 
class SAConv2d(ConvAWS2d):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 s=1,
                 p=None,
                 g=1,
                 d=1,
                 act=True,
                 bias=True):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=s,
            padding=autopad(kernel_size, p, d),
            dilation=d,
            groups=g,
            bias=bias)
        self.switch = torch.nn.Conv2d(
            self.in_channels,
            1,
            kernel_size=1,
            stride=s,
            bias=True)
        self.switch.weight.data.fill_(0)
        self.switch.bias.data.fill_(1)
        self.weight_diff = torch.nn.Parameter(torch.Tensor(self.weight.size()))
        self.weight_diff.data.zero_()
        self.pre_context = torch.nn.Conv2d(
            self.in_channels,
            self.in_channels,
            kernel_size=1,
            bias=True)
        self.pre_context.weight.data.fill_(0)
        self.pre_context.bias.data.fill_(0)
        self.post_context = torch.nn.Conv2d(
            self.out_channels,
            self.out_channels,
            kernel_size=1,
            bias=True)
        self.post_context.weight.data.fill_(0)
        self.post_context.bias.data.fill_(0)
 
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
 
    def forward(self, x):
        # pre-context
        avg_x = torch.nn.functional.adaptive_avg_pool2d(x, output_size=1)
        avg_x = self.pre_context(avg_x)
        avg_x = avg_x.expand_as(x)
        x = x + avg_x
        # switch
        avg_x = torch.nn.functional.pad(x, pad=(2, 2, 2, 2), mode="reflect")
        avg_x = torch.nn.functional.avg_pool2d(avg_x, kernel_size=5, stride=1, padding=0)
        switch = self.switch(avg_x)
        # sac
        weight = self._get_weight(self.weight)
        out_s = super()._conv_forward(x, weight, None)
        ori_p = self.padding
        ori_d = self.dilation
        self.padding = tuple(3 * p for p in self.padding)
        self.dilation = tuple(3 * d for d in self.dilation)
        weight = weight + self.weight_diff
        out_l = super()._conv_forward(x, weight, None)
        out = switch * out_s + (1 - switch) * out_l
        self.padding = ori_p
        self.dilation = ori_d
        # post-context
        avg_x = torch.nn.functional.adaptive_avg_pool2d(out, output_size=1)
        avg_x = self.post_context(avg_x)
        avg_x = avg_x.expand_as(out)
        out = out + avg_x
        return self.act(self.bn(out))
 
 
class BottleneckSA(nn.Module):
    """Standard bottleneck."""
 
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
 
        self.cv2 = SAConv2d(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
 
    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
 
 

class C3k2_SAConv(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""
 
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else BottleneckSA(self.c, self.c, shortcut, g) for _ in range(n)
        )
 


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck given arguments for ch_in, ch_out, number, shortcut, groups, expansion."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1, c2, s=1, e=4):
        """Initialize convolution with given parameters."""
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x):
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1, c2, s=1, is_first=False, n=1, e=4):
        """Initializes the ResNetLayer given arguments."""
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x):
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block."""

    def __init__(self, c1, c2, nh=1, ec=128, gc=512, scale=False):
        """Initializes MaxSigmoidAttnBlock with specified arguments."""
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None
        self.gl = nn.Linear(gc, ec)
        self.bias = nn.Parameter(torch.zeros(nh))
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False)
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0

    def forward(self, x, guide):
        """Forward process."""
        bs, _, h, w = x.shape

        guide = self.gl(guide)
        guide = guide.view(bs, -1, self.nh, self.hc)
        embed = self.ec(x) if self.ec is not None else x
        embed = embed.view(bs, self.nh, self.hc, h, w)

        aw = torch.einsum("bmchw,bnmc->bmhwn", embed, guide)
        aw = aw.max(dim=-1)[0]
        aw = aw / (self.hc**0.5)
        aw = aw + self.bias[None, :, None, None]
        aw = aw.sigmoid() * self.scale

        x = self.proj_conv(x)
        x = x.view(bs, self.nh, -1, h, w)
        x = x * aw.unsqueeze(2)
        return x.view(bs, -1, h, w)


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(self, c1, c2, n=1, ec=128, nh=1, gc=512, shortcut=False, g=1, e=0.5):
        """Initializes C2f module with attention mechanism for enhanced feature extraction and processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x, guide):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x, guide):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information."""

    def __init__(self, ec=256, ch=(), ct=512, nh=8, k=3, scale=False):
        """Initializes ImagePoolingAttn with specified arguments."""
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec))
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x, text):
        """Executes attention mechanism on input tensor x and guide tensor."""
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models."""

    def __init__(self):
        """Initializes ContrastiveHead with specified region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x, w):
        """Forward function of contrastive learning."""
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """
    Batch Norm Contrastive Head for YOLO-World using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    """

    def __init__(self, embed_dims: int):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def forward(self, x, w):
        """Forward function of contrastive learning."""
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a RepBottleneck module with customizable in/out channels, shortcuts, groups and expansion."""
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes RepCSP layer with given channels, repetitions, shortcut, groups and expansion ratio."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN."""

    def __init__(self, c1, c2, c3, c4, n=1):
        """Initializes CSP-ELAN layer with specified channel sizes, repetitions, and convolutions."""
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x):
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions."""

    def __init__(self, c1, c2, c3, c4):
        """Initializes ELAN1 layer with specified channel sizes."""
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv."""

    def __init__(self, c1, c2):
        """Initializes AConv module with convolution layers."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x):
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1, c2):
        """Initializes ADown module with convolution layers to downsample input from channels c1 to c2."""
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1, c2, c3, k=5):
        """Initializes SPP-ELAN block with convolution and max pooling layers for spatial pyramid pooling."""
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x):
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1, c2s, k=1, s=1, p=None, g=1):
        """Initializes the CBLinear module, passing inputs unchanged."""
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x):
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx):
        """Initializes CBFuse module with layer index for selective feature fusion."""
        super().__init__()
        self.idx = idx

    def forward(self, xs):
        """Forward pass through CBFuse layer."""
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class C3f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv((2 + n) * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = [self.cv2(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv3(torch.cat(y, 1))


class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
# 注释的虽有提升但是并没有把注意力成功的引入到C3k2中，后续可以尝试在C3k2中引入注意力机制，或者直接在C3k中引入注意力机制。
# class C3kPolar(nn.Module):
#     """C3kPolar is a CSP bottleneck module with polar coordinate convolution for enhanced feature extraction in neural networks."""

#     def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3,attn_enabled=True,sr_ratio=1):
#         """Initializes the C3kPolar module with specified channels, number of layers, and configurations."""
#         super().__init__()
#         self.c= int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, self.c, 1, 1)
#         self.cv2 = Conv(c1, self.c, 1, 1)
#         self.cv3 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
#         self.m = nn.ModuleList(
#             *(Bottleneck(self.c, self.c, shortcut, g, k=((k, k), (k, k)), e=1.0) for _ in range(n))
#         )
#         self.attn_enabled = attn_enabled
#         if self.attn_enabled:
#             estimated_num_patches = 64*64  # This is an estimate; adjust based on your input size and architecture
#             self.attn = PolaLinearAttention(dim=c2,num_patches=estimated_num_patches,sr_ratio=sr_ratio,num_heads=8)

#     def forward(self, x):
#         y = list(self.cv1(x).split((self.c,self.c),1))
#         y.append(self.m(y[-1]))
#         if self.attn_enabled:
#             B, C, H, W = self.cv2(torch.cat(y, 1)).shape
#             x = self.cv2(torch.cat(y, 1)).flatten(2).transpose(1, 2)  # (B, C, H*W) -> (B, H*W, C)
#             x = self.attn(x,H,W)  # (B, H*W, C)
#             x = x.transpose(1, 2).view(B, C, H, W)  # (B, C, H*W) -> (B, C, H, W)
#             return x

# 修复版
class C3kPolar(nn.Module):
    """C3kPolar with PolaLinearAttention + 残差 + 正确CSP结构"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3, attn_enabled=True, sr_ratio=1, num_heads=8):
        super().__init__()
        self.c = int(c2 * e)
        self.attn_enabled = attn_enabled

        # CSP 两路分支
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv(c1, self.c, 1, 1)

        # 中间瓶颈层
        self.m = nn.ModuleList([
            Bottleneck(self.c, self.c, shortcut, g, k=((k, k), (k, k)), e=1.0) for _ in range(n)
        ])

        # 注意力：只在中间维度做，不破坏通道结构
        if self.attn_enabled:
            self.attn = PolaLinearAttention(dim=self.c, num_heads=num_heads, sr_ratio=sr_ratio)

        # 最终融合卷积
        self.cv3 = Conv(2 * self.c, c2, 1)

    def forward(self, x):
        # 分支1
        a = self.cv1(x)

        # 分支2：bottleneck + 可选注意力
        b = self.cv2(x)
        for m in self.m:
            b = m(b)

        # 注意力作用在分支内部 + 残差，不破坏整体结构
        if self.attn_enabled:
            B, C, H, W = b.shape
            attn_in = b.flatten(2).transpose(1, 2)  # [B, C, H, W] → [B, HW, C]
            attn_out = self.attn(attn_in, H, W)
            attn_out = attn_out.transpose(1, 2).view(B, C, H, W)
            b = b + attn_out  # ✅ 残差连接，防止特征破坏

        # 融合
        return self.cv3(torch.cat((a, b), dim=1))


class C3k2Polar(C2f):
    """
    最终稳定版：C2f + C3kPolar + Polar注意力真正生效
    不掉点、不震荡、和 FocalWIoUv3 / MPDIoU 兼容
    """
    def __init__(self, c1, c2, n=1, c3k=True, e=0.5, g=1, shortcut=True, attn_enabled=True, sr_ratio=1):
        super().__init__(c1, c2, n, shortcut, g, e)

        # ✅ 关键：替换成带注意力的 C3kPolar
        self.m = nn.ModuleList(
            C3kPolar(self.c, self.c, n=2, shortcut=shortcut, g=g, e=e,
                     attn_enabled=attn_enabled, sr_ratio=sr_ratio) for _ in range(n)
        )

# 原本的 C3k2Polar 涨点了 这个
# class C3k2Polar(C2f):
#     def __init__(self, c1, c2, n=1, c3k=True, e=0.5, g=1, shortcut=True, attn_enabled=True, sr_ratio=1):
#         """
#         Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks with attention.
#         Args:
#             c1: Number of input channels.
#             c2: Number of output channels.
#             n: Number of repeated blocks.
#             c3k: If True, uses C3k blocks; otherwise, uses standard Bottleneck blocks.
#             e: Expansion ratio for hidden channels.
#             g: Groups for Bottleneck convolution.
#             shortcut: Whether to use shortcut in Bottleneck.
#             attn_enabled: Whether to enable PolaLinearAttention in C3k.
#             sr_ratio: Spatial reduction ratio for PolaLinearAttention.
#         """
#         # Call parent C2f init to set up basic structure (c, cv1, cv2, m placeholder)
#         super().__init__(c1, c2, n, shortcut, g, e)
        
#         # Override self.m based on c3k flag
#         if c3k:
#             print("Using C3k blocks with attention in C3k2Polar")
#             # Use our new C3k with attention
#             self.m = nn.ModuleList(
#                 C3k(self.c, self.c, n=2, shortcut=shortcut, g=g, e=e, attn_enabled=attn_enabled, sr_ratio=sr_ratio) for _ in range(n)
#             )
#         else:
#             # Fallback to standard Bottleneck
#             self.m = nn.ModuleList(
#                 Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
#             )
# class C3k2Polar(nn.Module):
#     """C3k2 block with integrated PolaLinearAttention."""
#     def __init__(self, c1, c2, n=1, c3k=True, e=0.5, g=1, shortcut=True, attn_enabled=True, sr_ratio=1):
#         super().__init__()
#         self.c = int(c2 * e)
#         self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1)
#         self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1, 1)

#         # 内部块
#         if c3k:
#             self.m = nn.ModuleList([nn.Identity() for _ in range(n)])  # 这里你可以替换为 C3k 或 C2f
#         else:
#             self.m = nn.ModuleList([nn.Identity() for _ in range(n)])

#         # 注意力
#         self.attn_enabled = attn_enabled
#         if attn_enabled:
#             self.attn = PolaLinearAttention(dim=self.c, num_heads=4, sr_ratio=sr_ratio)

#     def forward(self, x):
#         y = list(self.cv1(x).chunk(2, dim=1))
#         for m in self.m:
#             y.append(m(y[-1]))
#         x_out = torch.cat(y, dim=1)
#         x_out = self.cv2(x_out)

#         if self.attn_enabled:
#             B, C, H, W = x_out.shape
#             x_flat = x_out.flatten(2).transpose(1, 2)
#             if self.attn.dim != C:
#                 self.attn = PolaLinearAttention(dim=C, num_heads=4, sr_ratio=self.attn.sr_ratio)  # Update attention dimension if it doesn't match
#             x_attn = self.attn(x_flat, H, W)
#             x_out = x_attn.transpose(1, 2).view(B, C, H, W)

#         return x_out
    
class C3k2CSAM(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions and integrated CSAM attention."""

    def __init__(self, c1, c2, n=1, c3k=True, e=0.5, g=1, shortcut=True, 
                 attn_enabled=True, csam_config=None):
        """
        Initializes the C3k2 module with optional CSAM attention integration.
        Args:
            c1: Number of input channels.
            c2: Number of output channels.
            n: Number of repeated blocks.
            c3k: If True, uses a sub-CSP-like block internally; otherwise, uses standard Bottleneck blocks.
            e: Expansion ratio for hidden channels.
            g: Groups for Bottleneck convolution.
            shortcut: Whether to use shortcut in Bottleneck.
            attn_enabled: Whether to enable CSAM attention.
            csam_config: A dict containing CSAM initialization parameters like 
                         {'semantic': True, 'positional': True, 'slice': True, ...}.
                         If None, default config will be used.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        
        # Define internal blocks
        if c3k:
            # A simple sub-block that mimics the idea of C3/C2f within C3k2
            # This is an example; you can replace this logic with your C3k implementation
            self.m = nn.ModuleList(
                C2f(self.c, self.c, n=2, shortcut=shortcut, g=g, e=e) for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
            )
        
        # --- 新增：CSAM 注意力模块 ---
        self.attn_enabled = attn_enabled
        if attn_enabled:
            if csam_config is None:
                csam_config = {
                    'num_slices': c2, # Assuming num_slices refers to channel count for SliceAtt
                    'num_channels': c2,
                    'semantic': True,
                    'positional': True,
                    'slice': True,
                    'uncertainty': False, # Simplify for now
                    'rank': 5
                }
            # Ensure num_channels in config matches c2
            csam_config['num_channels'] = c2
            self.csam = CSAM(**csam_config)

    def forward(self, x):
        # Standard C2f-style forward pass
        y = list(self.cv1(x).split((self.c, self.c), 1))
        for m in self.m:
            y.append(m(y[-1]))
        out = self.cv2(torch.cat(y, 1))
        
        # Apply CSAM attention if enabled
        if self.attn_enabled:
            out = self.csam(out)
        
        return out
class C3k2DRM(C2f):
    """C3k2: Faster CSP Bottleneck with optional C3k blocks and Defensive Refinement Module (DRM)."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True, use_drm=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.use_drm = use_drm
        self.c = int(c2 * e)

        # 定义内部 Bottleneck / C3k 模块
        self.m = nn.ModuleList(
            C3k(self.c, self.c, n=2, shortcut=shortcut, g=g) if c3k else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )

        # cv1, cv2 与原始 C3k2 保持一致
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv((1 + n) * self.c, c2, 1, 1)

        # Defensive Refinement Module 可选
        if self.use_drm:
            self.drm = Defensive_Refinement_Module(dim=c2)

    def forward(self, x):
        # 初始通道压缩
        y = [self.cv1(x)]
        for m in self.m:
            y.append(m(y[-1]))

        x_out = self.cv2(torch.cat(y, 1))

        # 如果启用 DRM
        if self.use_drm:
            x_out = self.drm(x_out)

        return x_out

class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth wise separable convolutional block in RepVGG architecture."""

    def __init__(self, ed) -> None:
        """Initializes RepVGGDW with depthwise separable convolutional layers for efficient processing."""
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        """
        Performs a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        """
        Performs a forward pass of the RepVGGDW block without fusing the convolutions.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """
        Fuses the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """
    Conditional Identity Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        """Initializes the custom model with optional shortcut, scaling factor, and RepVGGDW layer."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x):
        """
        Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """
    C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use local key connection. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        """Initializes the module with specified parameters for channel, shortcut, local key, groups, and expansion."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """
    Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        """Initializes multi-head attention module with query, key, and value convolutions and positional encoding."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        """
        Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """
    PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        """Initializes the PSABlock with attention and feed-forward layers for enhanced feature extraction."""
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        """Executes a forward pass through PSABlock, applying attention and feed-forward layers to the input tensor."""
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """
    PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1, c2, e=0.5):
        """Initializes the PSA module with input/output channels and attention mechanism for feature extraction."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        """Executes forward pass in PSA module, applying attention and feed-forward layers to the input tensor."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """
    C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """Initializes the C2PSA module with specified input/output channels, number of layers, and expansion ratio."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        """Processes the input tensor 'x' through a series of PSA blocks and returns the transformed tensor."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2fPSA(C2f):
    """
    C2fPSA module with enhanced feature extraction using PSA blocks.

    This class extends the C2f module by incorporating PSA blocks for improved attention mechanisms and feature extraction.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.ModuleList): List of PSA blocks for feature extraction.

    Methods:
        forward: Performs a forward pass through the C2fPSA module.
        forward_split: Performs a forward pass using split() instead of chunk().

    Examples:
        >>> import torch
        >>> from ultralytics.models.common import C2fPSA
        >>> model = C2fPSA(c1=64, c2=64, n=3, e=0.5)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """Initializes the C2fPSA module, a variant of C2f with PSA blocks for enhanced feature extraction."""
        assert c1 == c2
        super().__init__(c1, c2, n=n, e=e)
        self.m = nn.ModuleList(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n))


class SCDown(nn.Module):
    """
    SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1, c2, k, s):
        """Initializes the SCDown module with specified input/output channels, kernel size, and stride."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x):
        """Applies convolution and downsampling to the input tensor in the SCDown module."""
        return self.cv2(self.cv1(x))
    


# (保持您提供的所有其他模块定义不变，如 custom_max, PositionalAttentionModule, 
# SemanticAttentionModule, SliceAttentionModule, CSAM, LayerNorm, MLKA, 
# PatchEmbed, PatchUnEmbed, ESSAttn, Defensive_Refinement_Module, 
# PolaLinearAttention 等)

# 假设 Conv 和 Bottleneck 是从 ultralytics.nn.modules 导入的
# from ultralytics.nn.modules import Conv, Bottleneck 

# --- 示例：将 MLKA 融入 C2f ---
class C2fWithMLKA(nn.Module):
    """C2f module integrated with MLKA attention mechanism."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, mlka_channels=None):
        """
        Initializes the C2fWithMLKA module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections in Bottleneck.
            g (int): Number of groups for Bottleneck convolution.
            e (float): Expansion ratio for hidden channels in C2f.
            mlka_channels (int, optional): Number of channels for MLKA. 
                                          If None, uses c2 (output channels).
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels for Bottleneck path
        self.cv1 = Conv(c1, 2 * self.c, 1, 1) # Split into 2*c channels
        self.cv2 = Conv((2 + n) * self.c, c2, 1) # Combine all paths
        # Bottleneck stack
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        
        # --- Add MLKA Attention ---
        # Determine the number of channels for MLKA
        mlka_in_channels = self.c # Or (2+n)*self.c if applying after concat, but that's less common
        if mlka_channels is not None:
            mlka_in_channels = mlka_in_channels if mlka_in_channels <= mlka_channels else mlka_channels
        self.mlka = MLKA(mlka_in_channels) # Apply MLKA to the main path after Bottlenecks

    def forward(self, x):
        """Forward pass through C2fWithMLKA layer."""
        # Split the output of cv1
        y1, y2 = self.cv1(x).chunk(2, dim=1) # y1 is the direct path, y2 goes through Bottlenecks
        
        # Process y2 through Bottleneck stack
        y2_processed = y2
        for m in self.m:
            y2_processed = m(y2_processed)
        
        # Apply MLKA to the processed path (or the direct path if preferred)
        y2_attended = self.mlka(y2_processed) # Apply attention to the feature map after bottlenecks
        
        # Concatenate: [y1 (direct), y2_attended (processed&attended), (optional other bottleneck outputs if n>1)]
        # Note: This assumes MLKA doesn't change the channel dimension significantly or is designed for it.
        # If MLKA changes channels, you might need to adjust cv2 or add a projection.
        # For n=1, this becomes [y1, y2_processed_by_m0, y2_attended_by_mlka] -> concat -> cv2
        # To match original C2f behavior more closely, let's apply MLKA *after* all bottlenecks are concatenated.
        # Revert y2 processing logic slightly:
        
        # --- Corrected Logic for applying MLKA after all bottlenecks are processed and potentially concatenated ---
        # Original C2f logic: y = list(cv1(x).chunk(2, 1)); y.extend(m(y[-1]) for m in self.m); return cv2(torch.cat(y, 1))
        # We'll follow original logic but apply MLKA to the 'main' path before final concat.
        
        # Split and get main path
        y_main = self.cv1(x).chunk(2, 1)[1] # Take the second half, shape: [B, c, H, W]
        
        # Process main path through bottlenecks, collecting intermediate outputs if needed
        bottleneck_outputs = []
        current_input = y_main
        for m in self.m:
            current_output = m(current_input)
            bottleneck_outputs.append(current_output)
            current_input = current_output # Feed output of one bottleneck as input to the next
        
        # Apply MLKA to the *last* bottleneck's output (or sum/avg of all if desired)
        attended_output = self.mlka(bottleneck_outputs[-1]) # Apply to the final output of the bottleneck chain
        
        # Prepare list for concatenation: [first_half_from_cv1, all_bottleneck_outputs_except_last, attended_last_output]
        # Or, more simply, replace the last bottleneck output with the attended one
        all_outputs = [self.cv1(x).chunk(2, 1)[0]] + bottleneck_outputs[:-1] + [attended_output]
        
        return self.cv2(torch.cat(all_outputs, dim=1))


# --- 示例：将 Defensive Refinement Module (DRM) 融入 C2f ---
class C2fWithDRM(nn.Module):
    """C2f module integrated with Defensive Refinement Module (DRM)."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, drm_channels=None):
        """
        Initializes the C2fWithDRM module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections in Bottleneck.
            g (int): Number of groups for Bottleneck convolution.
            e (float): Expansion ratio for hidden channels in C2f.
            drm_channels (int, optional): Number of channels for DRM. 
                                         If None, uses c2 (output channels).
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        
        # --- Add DRM Attention ---
        # DRM expects [B, C, H, W] input, so we apply it to the main path after bottlenecks
        drm_in_channels = self.c # Same reasoning as MLKA
        if drm_channels is not None:
            drm_in_channels = drm_in_channels if drm_in_channels <= drm_channels else drm_channels
        self.drm = Defensive_Refinement_Module(drm_in_channels)

    def forward(self, x):
        """Forward pass through C2fWithDRM layer."""
        # Original C2f logic up to bottleneck processing
        y_main = self.cv1(x).chunk(2, 1)[1] # Take the second half
        
        bottleneck_outputs = []
        current_input = y_main
        for m in self.m:
            current_output = m(current_input)
            bottleneck_outputs.append(current_output)
            current_input = current_output

        # Apply DRM to the *last* bottleneck's output
        refined_output = self.drm(bottleneck_outputs[-1]) # Shape: [B, c, H, W]

        # Prepare outputs for concatenation
        all_outputs = [self.cv1(x).chunk(2, 1)[0]] + bottleneck_outputs[:-1] + [refined_output]
        
        return self.cv2(torch.cat(all_outputs, dim=1))


# --- 示例：将 PolaLinearAttention 融入 C2f ---
# PolaLinearAttention 需要特定的输入格式 [B, N, C] (tokenized sequence) 和 H, W
class C2fWithPolaLinearAtt(nn.Module):
    """C2f module integrated with PolaLinearAttention mechanism."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, pola_heads=8, pola_sr_ratio=1):
        """
        Initializes the C2fWithPolaLinearAtt module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections in Bottleneck.
            g (int): Number of groups for Bottleneck convolution.
            e (float): Expansion ratio for hidden channels in C2f.
            pola_heads (int): Number of attention heads for PolaLinearAttention.
            pola_sr_ratio (int): Spatial reduction ratio for PolaLinearAttention.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        
        # --- Add PolaLinearAttention ---
        self.pola_attn = PolaLinearAttention(
            dim=self.c, # Apply attention to the main path after bottlenecks
            num_patches=self.c, # Placeholder; actual patches depend on spatial size after bottlenecks
                               # This needs dynamic calculation or a fixed estimate
            num_heads=pola_heads,
            sr_ratio=pola_sr_ratio
        )
        # Note: PolaLinearAttention expects N (sequence length) = H*W, 
        # so we need to handle patch embedding/unembedding within the forward pass.

    def forward(self, x):
        """Forward pass through C2fWithPolaLinearAtt layer."""
        y_main = self.cv1(x).chunk(2, 1)[1] # [B, c, H, W]
        
        bottleneck_outputs = []
        current_input = y_main
        for m in self.m:
            current_output = m(current_input)
            bottleneck_outputs.append(current_output)
            current_input = current_output

        # Get the last bottleneck output and its spatial dimensions
        last_bottleneck_out = bottleneck_outputs[-1] # [B, c, H', W']
        B, C, H_prime, W_prime = last_bottleneck_out.shape
        
        # Apply PolaLinearAttention: Requires [B, N, C] format where N=H'*W'
        last_bottleneck_out_flat = last_bottleneck_out.flatten(2).transpose(1, 2) # [B, H'*W', C]
        
        attended_out_flat = self.pola_attn(last_bottleneck_out_flat, H_prime, W_prime) # [B, H'*W', C]
        
        # Reshape back to [B, C, H', W']
        attended_out = attended_out_flat.transpose(1, 2).view(B, C, H_prime, W_prime)

        # Prepare outputs for concatenation
        all_outputs = [self.cv1(x).chunk(2, 1)[0]] + bottleneck_outputs[:-1] + [attended_out]
        
        return self.cv2(torch.cat(all_outputs, dim=1))


# --- 原始 C2fChange (假设 Conv 和 Bottleneck 已定义) ---
class C2fChange(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1)) # Split initial output
        y.extend(m(y[-1]) for m in self.m) # Process through bottlenecks, appending each output
        return self.cv2(torch.cat(y, 1)) # Concatenate all outputs and project

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

# --- 使用示例 ---
# 如果要使用融合了注意力的 C2f，可以在定义模型时替换
# model_config = {
#     # ... other layers ...
#     [-1, 6, C2fWithMLKA, [256, 256, 3]], # Replace C2f with C2fWithMLKA
#     # [-1, 6, C2fWithDRM, [256, 256, 3]], # Or use C2fWithDRM
#     # [-1, 6, C2fWithPolaLinearAtt, [256, 256, 3]], # Or use C2fWithPolaLinearAtt
#     # ... rest of the model ...
# }

# --- 关于 CSAM ---
# CSAM 是一个组合了多种注意力机制的模块 (Semantic, Positional, Slice)。
# 要将其集成到 C2f，可以像 MLKA 或 DRM 一样，在 `bottleneck_outputs[-1]` 上应用 CSAM。
# 例如：
# self.csam = CSAM(num_slices=c, num_channels=c, semantic=True, positional=True, slice=False) # Adjust as needed
# 在 forward 中:
# attended_output = self.csam(bottleneck_outputs[-1])
# 然后继续拼接和投影。
class Bottleneck_MALA(nn.Module):
    """Standard bottleneck with MALA attention."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=1.0):
        super().__init__()
        c_ = int(c2 * e)
        num_heads = max(1, c_ // 32)
        # 确保 c_ 能被 num_heads 整除
        head_dim = c_ // num_heads
        c_ = head_dim * num_heads
        
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.att = AddLinearAttention(c_, num_heads=num_heads)
        self.rope = RoPE(embed_dim=c_, num_heads=num_heads)  # 内置 RoPE
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        residual = x
        x = self.cv1(x)
        h, w = x.shape[-2:]
        sin, cos = self.rope((h, w))  # 动态生成位置编码
        x = self.att(x, sin, cos)
        x = self.cv2(x)
        return x + residual if self.add else x


class C2f_MALA(nn.Module):
    """Faster Implementation of CSP Bottleneck with MALA attention."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        # 修正 k 的传入方式
        self.m = nn.ModuleList(
            Bottleneck_MALA(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) 
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))