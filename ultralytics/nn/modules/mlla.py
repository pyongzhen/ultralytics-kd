#coding=gbk
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, dropout=0, norm=nn.BatchNorm2d, act_func=nn.ReLU):
        super(ConvLayer, self).__init__()
        self.dropout = nn.Dropout2d(dropout, inplace=False) if dropout > 0 else None
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=bias,
        )
        self.norm = norm(num_features=out_channels) if norm else None
        self.act = act_func() if act_func else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class RoPE(torch.nn.Module):
    r""" 优化的 Rotary Positional Embedding (支持任意 H×W)."""
    def __init__(self, base=10000):
        super(RoPE, self).__init__()
        self.base = base

    def forward(self, x, H, W):
        """
        Args:
            x: input features with shape of (B, N, C) where N = H * W
        """
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        
        feature_dim = x.shape[-1]
        k_max = feature_dim // 2
        
        # 优化 theta 计算
        theta = 1.0 / (self.base ** (torch.arange(0, k_max, 2, device=x.device) / k_max))
        
        # 生成位置索引
        pos_h = torch.arange(H, device=x.device).unsqueeze(1)  # [H, 1]
        pos_w = torch.arange(W, device=x.device).unsqueeze(0)  # [1, W]
        
        # 计算位置编码
        pos = pos_h * W + pos_w  # [H, W]
        pos = pos.flatten().unsqueeze(1)  # [N, 1]
        
        # 生成旋转矩阵
        angle = pos * theta  # [N, k_max//2]
        cos_angle = torch.cos(angle)
        sin_angle = torch.sin(angle)
        
        # 扩展旋转矩阵
        cos_angle = cos_angle.repeat(1, 2).unsqueeze(1)  # [N, 1, k_max]
        sin_angle = sin_angle.repeat(1, 2).unsqueeze(1)  # [N, 1, k_max]
        
        # 应用旋转
        x1, x2 = x[..., :k_max], x[..., k_max:]
        x = torch.cat([
            x1 * cos_angle - x2 * sin_angle,
            x1 * sin_angle + x2 * cos_angle
        ], dim=-1)
        
        return x


class LinearAttentionBase(nn.Module):
    r""" Enhanced Linear Attention with LePE and RoPE (支持任意 H×W)."""

    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., **kwargs):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        
        # 修改为独立的 Q, K, V 投影
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        
        self.elu = nn.ELU()
        self.lepe = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.rope = RoPE()  # 无 input_resolution 依赖
        
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        # 优化 H/W 计算
        h = int(n ** 0.5)
        w = n // h
        
        num_heads = self.num_heads
        head_dim = self.head_dim

        # 独立投影 Q, K, V
        q = self.q_proj(x).reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
        k = self.k_proj(x).reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
        v = self.v_proj(x).reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
        
        # 应用 RoPE
        q = self.rope(q.permute(0, 2, 1, 3), h, w).permute(0, 2, 1, 3)  # [B, H, N, D]
        k = self.rope(k.permute(0, 2, 1, 3), h, w).permute(0, 2, 1, 3)  # [B, H, N, D]
        
        # 应用 ELU 激活
        q = self.elu(q) + 1.0
        k = self.elu(k) + 1.0
        
        # 应用 LePE
        lepe = self.lepe(v.permute(0, 2, 3, 1).reshape(b, -1, h, w)).reshape(b, num_heads, head_dim, n).permute(0, 1, 3, 2)  # [B, H, N, D]
        
        # 优化注意力计算
        kv = (k.transpose(-2, -1) @ v) * self.scale  # [B, H, D, D]
        x = q @ kv  # [B, H, N, D]
        
        # 合并注意力输出和 LePE
        x = x + lepe
        x = x.transpose(1, 2).reshape(b, n, c)  # [B, N, C]
        
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, num_heads={self.num_heads}'


class LinearAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # ? 添加可学习温度系数（初始化为 1.0）
        self.tau = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):  # x: [B, L, C]
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, L, head_dim]

        # ? 应用可学习温度到 q 和 k 的 logits
        tau = self.tau.clamp(min=1e-6, max=10.0)  # 防止数值不稳定

        # 方式1：作用于 softmax 前的 logits（推荐）
        q = q / tau
        k = k / tau

        # 执行线性注意力（MLLA 标准流程）
        k = F.softmax(k, dim=-2)      # 对 token 维度归一化 (L)
        q = F.softmax(q, dim=-1)      # 对 head_dim 维度归一化

        context = torch.matmul(k.transpose(-2, -1), v)  # [B, heads, head_dim, head_dim]
        out = torch.matmul(q, context).transpose(1, 2).reshape(B, L, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

    def extra_repr(self):
        return f"tau={self.tau.item():.4f}"




class MLLABlock(nn.Module):
    r""" Enhanced MLLA Block (支持任意 H×W)."""

    def __init__(self, dim, num_heads, mlp_ratio=3., qkv_bias=True, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio  # 调整 MLP 扩展比为 3

        # 改进 CPE 层
        self.cpe1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.cpe2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        
        # 简化输入处理路径
        self.dwc = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.act = nn.SiLU()
        
        # 使用改进的 LinearAttention
        self.attn = LinearAttention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_drop=drop)
        
        # 优化 MLP 结构
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop)
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        # 检查输入格式并转换为(B, L, C)
        if x.dim() == 4:  # (B, C, H, W)格式
            B, C, H, W = x.shape
            x = x.flatten(2).permute(0, 2, 1)  # 转换为(B, L, C)
            L = H * W
        else:  # 已经是(B, L, C)格式
            B, L, C = x.shape
            # 优化 H/W 计算
            H = int(L ** 0.5)
            W = L // H

        # 改进的 CPE 处理
        cpe_x = self.cpe1(x.permute(0, 2, 1).reshape(B, C, H, W)).flatten(2).permute(0, 2, 1)
        x = x + cpe_x
        shortcut = x

        # 简化的注意力前处理
        x = self.norm1(x)
        x = self.act(self.dwc(x.permute(0, 2, 1).reshape(B, C, H, W))).flatten(2).permute(0, 2, 1)

        # 应用改进的注意力机制
        x = self.attn(x)

        # 残差连接
        x = shortcut + self.drop_path(x)
        x = x + self.cpe2(x.permute(0, 2, 1).reshape(B, C, H, W)).flatten(2).permute(0, 2, 1)

        # 优化的 FFN
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        # 如果原始输入是(B, C, H, W)格式，转换回该格式
        if x.dim() == 3:
            x = x.permute(0, 2, 1).reshape(B, C, H, W)
        
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, num_heads={self.num_heads}, mlp_ratio={self.mlp_ratio}"


class PatchMerging(nn.Module):
    r""" Patch Merging Layer (支持任意 H×W)."""

    def __init__(self, dim, ratio=4.0):
        super().__init__()
        self.dim = dim
        in_channels = dim
        out_channels = 2 * dim
        self.conv = nn.Sequential(
            ConvLayer(in_channels, int(out_channels * ratio), kernel_size=1, norm=None),
            ConvLayer(int(out_channels * ratio), int(out_channels * ratio), kernel_size=3, stride=2, padding=1, groups=int(out_channels * ratio), norm=None),
            ConvLayer(int(out_channels * ratio), out_channels, kernel_size=1, act_func=None)
        )

    def forward(self, x):
        """
        x: B, H*W, C
        """
        B, L, C = x.shape
        # ? 动态计算 H, W
        h, w = None, None
        for h_try in range(int(L**0.5), 0, -1):
            if L % h_try == 0:
                w_try = L // h_try
                h, w = h_try, w_try
                break
        if h is None:
            raise ValueError(f"Cannot factorize sequence length {L} into H*W")
        
        x = self.conv(x.reshape(B, h, w, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        return x


class BasicLayer(nn.Module):
    """ A basic MLLA layer for one stage (支持任意 H×W)."""

    def __init__(self, dim, depth, num_heads, mlp_ratio=4., qkv_bias=True, drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            MLLABlock(dim=dim, num_heads=num_heads,
                      mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop,
                      drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, depth={self.depth}"


class PatchEmbed(nn.Module):
    r""" Patch Embedding without fixed resolution (YOLO 适配版)."""

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.conv1 = ConvLayer(in_chans, embed_dim // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False, act_func=None)
        )
        self.conv3 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim * 4, kernel_size=3, stride=2, padding=1, bias=False),
            ConvLayer(embed_dim * 4, embed_dim, kernel_size=1, bias=False, act_func=None)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x) + x
        x = self.conv3(x)
        x = x.flatten(2).transpose(1, 2)
        return x  # [B, H*W, C]


class MLLA(nn.Module):
    r""" MLLA for YOLO (多尺度特征输出)."""

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 mlp_ratio=4., qkv_bias=True, drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, use_checkpoint=False, **kwargs):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio

        # Patch embedding (移除 img_size 依赖)
        self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, drop=drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint)
            self.layers.append(layer)

        self.norm = norm_layer(int(embed_dim * 2 ** (self.num_layers - 1)))  # final norm layer

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        x = self.patch_embed(x)  # [B, H*W, C]
        features = []

        for i_layer, layer in enumerate(self.layers):
            x = layer(x)
            # 每层后保存特征图（用于 YOLO Neck）
            B, L, C = x.shape
            # ? 动态计算 H, W
            h, w = None, None
            for h_try in range(int(L**0.5), 0, -1):
                if L % h_try == 0:
                    w_try = L // h_try
                    h, w = h_try, w_try
                    break
            if h is None:
                raise ValueError(f"Layer {i_layer}: L={L} is not factorizable into H*W.")
            feat = x.transpose(1, 2).view(B, C, h, w)  # [B, C, H, W]
            features.append(feat)

        # 返回最后 3 个 stage 的特征 (P3, P4, P5)
        return tuple(features[-3:])  # (C3, C4, C5)

    def forward(self, x):
        # 返回多尺度特征图，适配 YOLO
        return self.forward_features(x)