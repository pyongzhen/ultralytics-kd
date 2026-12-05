# coding: gbk
# ultralytics/nn/modules/mlla_agca_fusion.py

import torch
import torch.nn as nn
from .mlla import MLLABlock
from .AGCA import AGCA
from .conv import Conv1


class GateMLCA(nn.Module):
    """
    融合 MLLA Block 与 AGCA 的注意力模块，使用门控机制（Gated Fusion）替代残差连接
    """
    def __init__(self, dim, num_heads, mlp_ratio=3., qkv_bias=True, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, agca_ratio=4):
        super().__init__()
        
        # 两个独立分支
        self.mlla_block = MLLABlock(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop,
            drop_path=drop_path,
            act_layer=act_layer,
            norm_layer=norm_layer
        )
        self.agca = AGCA(in_channel=dim, ratio=agca_ratio)
        
        # 门控网络：生成权重 g ∈ [0,1]，用于融合两个分支
        # 使用通道级门控（更精细）或空间-通道联合门控（更强大）
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),          # (B, C, 1, 1)
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Sigmoid()                      # 输出每个通道的权重
        )

    def forward(self, x):
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            out: 自适应融合后的特征 (B, C, H, W)
        """
        # 并行提取两种特征
        feat_mlla = self.mlla_block(x)   # 局部增强 (B, C, H, W)
        feat_agca = self.agca(x)         # 全局增强 (B, C, H, W)
        
        # 计算门控权重（基于原始输入 x 的全局语义）
        g = self.gate(x)                 # (B, C, 1, 1) → 广播到 (B, C, H, W)
        
        # 加权融合：g * MLLA + (1 - g) * AGCA
        out = g * feat_mlla + (1 - g) * feat_agca
        
        return out
class PSAGMLCA(nn.Module):
    def __init__(self, c1, c2, e=0.5):
        """初始化PSA模块，融合AGCA注意力机制"""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv1(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv1(2 * self.c, c1, 1)

        # 使用AGCA作为注意力机制，替代原来的Attention模块
        self.attn = GateMLCA(dim=self.c, num_heads=4, agca_ratio=4)  # 使用AGCA模块

        self.ffn = nn.Sequential(
            Conv1(self.c, self.c * 2, 1),
            Conv1(self.c * 2, self.c, 1, act=False)
        )

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)  # 使用AGCA进行注意力处理
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))