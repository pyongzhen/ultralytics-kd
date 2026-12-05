# coding:gbk
import math
import torch
import torch.nn.functional as F
import torch.nn as nn
from timm.models.layers import DropPath, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
from fvcore.nn import FlopCountAnalysis, flop_count_table
import time
from einops import rearrange
from einops.layers.torch import Rearrange
from typing import Tuple,Optional

# Swish激活函数的高效实现
class SwishImplementation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i):
        result = i * torch.sigmoid(i)
        ctx.save_for_backward(i)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        i = ctx.saved_tensors[0]
        sigmoid_i = torch.sigmoid(i)
        return grad_output * (sigmoid_i * (1 + i * (1 - sigmoid_i)))

class MemoryEfficientSwish(nn.Module):
    def forward(self, x):
        return SwishImplementation.apply(x)

# RoPE位置编码相关函数
def rotate_every_two(x):
    """旋转位置编码辅助函数：将特征按照奇偶索引分组并旋转"""
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    x = torch.stack([-x2, x1], dim=-1)
    return x.flatten(-2)

def theta_shift(x, sin, cos):
    """应用RoPE位置编码：通过旋转操作将位置信息融合到特征中"""
    return (x * cos) + (rotate_every_two(x) * sin)

class RoPE(nn.Module):
    """
    旋转位置编码 (Rotary Position Embedding)
    为每个位置生成正弦和余弦旋转矩阵，用于将位置信息融入注意力计算
    """
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        # 生成旋转角度参数
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 4))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.register_buffer('angle', angle)

    def forward(self, slen: Tuple[int]):
        """
        根据输入特征图的尺寸生成RoPE编码
        Args:
            slen: (height, width) - 特征图的空间尺寸
        Returns:
            (sin, cos) - 旋转编码的正弦和余弦分量
        """
        h, w = slen
        # 分别为高度和宽度维度生成位置索引
        index_h = torch.arange(h).to(self.angle)
        index_w = torch.arange(w).to(self.angle)
        
        # 计算高度维度的旋转编码
        sin_h = torch.sin(index_h[:, None] * self.angle[None, :])
        cos_h = torch.cos(index_h[:, None] * self.angle[None, :])
        # 计算宽度维度的旋转编码
        sin_w = torch.sin(index_w[:, None] * self.angle[None, :])
        cos_w = torch.cos(index_w[:, None] * self.angle[None, :])
        
        # 扩展并拼接高度和宽度的旋转编码
        sin_h = sin_h.unsqueeze(1).repeat(1, w, 1)
        sin_w = sin_w.unsqueeze(0).repeat(h, 1, 1)
        sin = torch.cat([sin_h, sin_w], -1)
        
        cos_h = cos_h.unsqueeze(1).repeat(1, w, 1)
        cos_w = cos_w.unsqueeze(0).repeat(h, 1, 1)
        cos = torch.cat([cos_h, cos_w], -1)
        
        # 展平为序列形式返回
        return (sin.flatten(0, 1), cos.flatten(0, 1))

class LayerNorm2d(nn.Module):
    """适用于2D特征图的LayerNorm实现"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor):
        """
        对2D特征图应用LayerNorm
        Args:
            x: (batch, channels, height, width) 格式的特征图
        Returns:
            归一化后的特征图
        """
        x = x.permute(0, 2, 3, 1).contiguous()  # (b, h, w, c)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # (b, c, h, w)
        return x

class AddLinearAttention(nn.Module):
    """
    MALA核心组件：增强型线性注意力机制
    结合了线性注意力的高效性和自注意力的表达能力
    使用残差连接和局部位置增强提升性能
    """
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # 一次性投影查询、键、值和输出门控
        self.qkvo = nn.Conv2d(dim, dim * 4, 1)  # 查询、键、值和输出门控投影
        # 局部位置增强 (LEPE) 卷积
        self.lepe = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)  # 深度可分离卷积实现位置增强
        self.proj = nn.Conv2d(dim, dim, 1)  # 最终输出投影
        self.scale = self.head_dim ** -0.5  # 注意力缩放因子
        self.elu = nn.ELU()  # 指数线性单元激活函数

    def forward(self, x: torch.Tensor, sin: Optional[torch.Tensor] = None, cos: Optional[torch.Tensor] = None):
        """
        增强型线性注意力前向计算
        Args:
            x: 输入特征图
            sin, cos: 可选 RoPE位置编码。若为 None，则跳过 RoPE。
        Returns:
            注意力增强后的特征图
        """
        B, C, H, W = x.shape
        qkvo = self.qkvo(x)  # (b, 4*c, h, w)
        qkv = qkvo[:, :3*self.dim, :, :]
        o = qkvo[:, 3*self.dim:, :, :]  # 输出门控
        
        # 计算局部位置增强特征
        lepe = self.lepe(qkv[:, 2*self.dim:, :, :])  # 基于值的局部位置增强

        # 重新排列维度，准备多头注意力计算
        q, k, v = rearrange(qkv, 'b (m n d) h w -> m b n (h w) d', m=3, n=self.num_heads)

        # MALA核心增强：应用ELU激活并加1，确保注意力的正定性和稳定性
        q = self.elu(q) + 1
        k = self.elu(k) + 1

        # 计算记忆增强项 z (用于调整注意力分布)
        z = q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) * self.scale

        # 可选地应用RoPE位置编码（若 sin/cos 提供）
        if (sin is not None) and (cos is not None):
            q = theta_shift(q, sin, cos)
            k = theta_shift(k, sin, cos)

        # 高效线性注意力计算（O(N)复杂度）
        kv = (k.transpose(-2, -1) * (self.scale / (H*W)) ** 0.5) @ (v * (self.scale / (H*W)) ** 0.5)
        
        # MALA的关键创新：记忆增强的注意力计算
        # 1 + 1/(z+ε) 项用于动态调整注意力权重
        # 减去 z * v_mean 避免梯度消失问题
        res = q @ kv * (1 + 1/(z + 1e-6)) - z * v.mean(dim=2, keepdim=True)

        # 重新排列回空间维度并添加局部位置增强
        res = rearrange(res, 'b n (h w) d -> b (n d) h w', h=H, w=W)
        res = res + lepe  # 添加局部位置增强
        return self.proj(res * o)  # 应用输出门控
    
    

class VanillaSelfAttention(nn.Module):
    """
    标准自注意力机制实现
    作为MALA模型中的另一种注意力选项
    """
    def __init__(self, dim, num_heads):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.qkvo = nn.Conv2d(dim, dim * 4, 1)  # 查询、键、值和输出门控投影
        self.lepe = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)  # 局部位置增强
        self.proj = nn.Conv2d(dim, dim, 1)  # 输出投影

    def forward(self, x: torch.Tensor, sin: Optional[torch.Tensor] = None, cos: Optional[torch.Tensor] = None):
        """标准自注意力前向计算，sin/cos 可选（若未提供则跳过 RoPE）"""
        B, C, H, W = x.shape
        qkvo = self.qkvo(x)  # (b, 4*c, h, w)
        qkv = qkvo[:, :3*self.dim, :, :]
        o = qkvo[:, 3*self.dim:, :, :]  # 输出门控
        lepe = self.lepe(qkv[:, 2*self.dim:, :, :])  # 局部位置增强

        # 多头注意力计算
        q, k, v = rearrange(qkv, 'b (m n d) h w -> m b n (h w) d', m=3, n=self.num_heads)

        # 可选地应用RoPE位置编码
        if (sin is not None) and (cos is not None):
            q = theta_shift(q, sin, cos)
            k = theta_shift(k, sin, cos)

        # 标准自注意力计算
        attn = torch.softmax(self.scale * q @ k.transpose(-1, -2), dim=-1)
        res = attn @ v  # 注意力加权和

        # 重新排列并添加局部位置增强
        res = rearrange(res, 'b n (h w) d -> b (n d) h w', h=H, w=W)
        res = res + lepe  # 添加局部位置增强
        return self.proj(res * o)  # 应用输出门控

class FeedForwardNetwork(nn.Module):
    """前馈网络模块，用于MALA块中的特征转换"""
    def __init__(
        self,
        embed_dim,
        ffn_dim,
        activation_fn=F.gelu,
        dropout=0.0,
        activation_dropout=0.0,
        subconv=True
        ):
        super().__init__()
        self.embed_dim = embed_dim
        self.activation_fn = activation_fn
        self.activation_dropout_module = torch.nn.Dropout(activation_dropout)
        self.dropout_module = torch.nn.Dropout(dropout)
        self.fc1 = nn.Conv2d(self.embed_dim, ffn_dim, 1)  # 升维卷积
        self.fc2 = nn.Conv2d(ffn_dim, self.embed_dim, 1)  # 降维卷积
        # 可选的深度可分离卷积，增强空间信息交互
        self.dwconv = nn.Conv2d(ffn_dim, ffn_dim, 3, 1, 1, groups=ffn_dim) if subconv else None

    def reset_parameters(self):
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()
        if self.dwconv is not None:
            self.dwconv.reset_parameters()

    def forward(self, x: torch.Tensor):
        """前馈网络前向计算"""
        x = self.fc1(x)  # 升维
        x = self.activation_fn(x)  # 激活
        x = self.activation_dropout_module(x)
        if self.dwconv is not None:
            residual = x
            x = self.dwconv(x)  # 深度卷积增强空间特征
            x = x + residual  # 残差连接
        x = self.fc2(x)  # 降维
        x = self.dropout_module(x)
        return x

class Block(nn.Module):
    """
    MALA的基本构建块
    包含注意力机制和前馈网络两个主要组件
    支持特征图上的残差连接和层归一化
    """
    def __init__(self, flag, embed_dim, num_heads, ffn_dim, drop_path=0., layerscale=False, layer_init_value=1e-6):
        super().__init__()
        self.layerscale = layerscale  # 是否使用LayerScale
        self.embed_dim = embed_dim
        self.norm1 = LayerNorm2d(embed_dim, eps=1e-6)  # 注意力前的归一化
        # 根据flag选择注意力类型：'l'表示线性注意力，'v'表示标准自注意力
        assert flag in ['l', 'v']
        if flag == 'l':
            self.attn = AddLinearAttention(embed_dim, num_heads)  # MALA的核心线性注意力
        else:
            self.attn = VanillaSelfAttention(embed_dim, num_heads)  # 标准自注意力
        self.drop_path = DropPath(drop_path)  # 随机深度 DropPath
        self.norm2 = LayerNorm2d(embed_dim, eps=1e-6)  # 前馈网络前的归一化
        self.ffn = FeedForwardNetwork(embed_dim, ffn_dim)  # 前馈网络
        # 额外的位置编码卷积
        self.pos = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, groups=embed_dim)  # 深度可分离卷积

        # LayerScale参数，用于稳定训练
        if layerscale:
            self.gamma_1 = nn.Parameter(layer_init_value * torch.ones(1, embed_dim, 1, 1), requires_grad=True)
            self.gamma_2 = nn.Parameter(layer_init_value * torch.ones(1, embed_dim, 1, 1), requires_grad=True)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
        """MALA块前向计算"""
        # 添加额外的位置信息
        x = x + self.pos(x)
        
        # 应用注意力机制
        if self.layerscale:
            # 使用LayerScale的残差连接
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x), sin, cos))
            x = x + self.drop_path(self.gamma_2 * self.ffn(self.norm2(x)))
        else:
            # 标准残差连接
            x = x + self.drop_path(self.attn(self.norm1(x), sin, cos))
            x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x

class PatchMerging(nn.Module):
    """特征图降采样模块，用于MALA中的特征金字塔构建"""
    def __init__(self, dim, out_dim):
        super().__init__()
        self.dim = dim
        # 3x3卷积用于降采样和通道维度调整
        self.reduction = nn.Conv2d(dim, out_dim, 3, 2, 1)
        self.norm = nn.BatchNorm2d(out_dim)  # 批归一化

    def forward(self, x):
        """降采样并调整通道维度"""
        x = self.reduction(x)  # (b, oc, oh, ow)
        x = self.norm(x)
        return x

class BasicLayer(nn.Module):
    """
    MALA的基本层，包含多个连续的MALA块
    负责特征提取和处理
    """
    def __init__(self, flags, embed_dim, out_dim, depth, num_heads,
                 ffn_dim=96., drop_path=0.,
                 downsample: PatchMerging=None,
                 layerscale=False, layer_init_value=1e-6):

        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        # RoPE位置编码
        self.RoPE = RoPE(embed_dim, num_heads)

        # 构建多个MALA块
        self.blocks = nn.ModuleList([
            Block(flags[i], embed_dim, num_heads, ffn_dim, 
                     drop_path[i] if isinstance(drop_path, list) else drop_path, layerscale, layer_init_value)
            for i in range(depth)])

        # 降采样模块
        if downsample is not None:
            self.downsample = downsample(dim=embed_dim, out_dim=out_dim)
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor):
        """MALA层前向计算"""
        _, _, h, w = x.size()
        # 为当前特征图尺寸生成RoPE编码
        sin, cos = self.RoPE((h, w))
        # 依次通过每个MALA块
        for blk in self.blocks:
            x = blk(x, sin, cos)
        # 可选的降采样
        if self.downsample is not None:
            x = self.downsample(x)
        return x

class PatchEmbed(nn.Module):
    """
    图像块嵌入模块
    将输入图像转换为特征块序列
    """
    def __init__(self, in_chans=3, embed_dim=96):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        # 多级卷积用于特征提取和维度扩展
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim//2, 3, 2, 1),
            nn.BatchNorm2d(embed_dim//2),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim//2, 3, 1, 1),
            nn.BatchNorm2d(embed_dim//2),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim//2, 3, 1, 1),
            nn.BatchNorm2d(embed_dim//2),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim, 3, 2, 1),
            nn.BatchNorm2d(embed_dim),
        )
        
    def forward(self, x):
        """将输入图像转换为特征块"""
        B, C, H, W = x.shape
        x = self.proj(x)  # (b, c, h, w)
        return x

class MALA(nn.Module):
    """
    MALA (Memory-Augmented Linear Attention) 模型主类
    结合了线性注意力的效率和自注意力的表达能力
    通过记忆增强机制提升注意力捕获长距离依赖的能力
    """
    def __init__(self, in_chans=3, num_classes=1000, flagss=[['l']*10, ['l']*10, ['v', 'v']*20, ['v']*10],
                 embed_dims=[96, 192, 384, 768], depths=[4, 2, 6, 2], num_heads=[3, 6, 12, 24], 
                 mlp_ratios=[3, 3, 3, 3], drop_path_rate=0.1, 
                 projection=1024, layerscales=[False, False, False, False], layer_init_values=[1e-6, 1e-6, 1e-6, 1e-6]):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dims[0]
        self.num_features = embed_dims[-1]
        self.mlp_ratios = mlp_ratios

        # 图像分块嵌入
        self.patch_embed = PatchEmbed(in_chans=in_chans, embed_dim=embed_dims[0])


        # 随机深度衰减规则
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # 随机深度概率

        # 构建多层特征提取网络
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                flags=flagss[i_layer],  # 每层的注意力类型配置
                embed_dim=embed_dims[i_layer],  # 输入通道维度
                out_dim=embed_dims[i_layer+1] if (i_layer < self.num_layers - 1) else None,  # 输出通道维度
                depth=depths[i_layer],  # 块数量
                num_heads=num_heads[i_layer],  # 注意力头数
                ffn_dim=int(mlp_ratios[i_layer]*embed_dims[i_layer]),  # 前馈网络维度
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # 随机深度
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,  # 降采样
                layerscale=layerscales[i_layer],  # 是否使用LayerScale
                layer_init_value=layer_init_values[i_layer]  # LayerScale初始值
            )
            self.layers.append(layer)
            
        # 特征投影和分类头
        self.proj = nn.Conv2d(self.num_features, projection, 1)  # 特征维度投影
        self.norm = nn.BatchNorm2d(projection)  # 批归一化
        self.swish = MemoryEfficientSwish()  # 激活函数
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.head = nn.Conv2d(projection, num_classes, 1) if num_classes > 0 else nn.Identity()  # 分类头

        # 参数初始化
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """模块参数初始化"""
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)  # 截断正态分布初始化
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)  # 偏置初始化为0
        elif isinstance(m, nn.LayerNorm):
            try:
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            except:
                pass

    @torch.jit.ignore
    def no_weight_decay(self):
        """指定不需要权重衰减的参数"""
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        """指定不需要权重衰减的参数名称模式"""
        return {'relative_position_bias_table'}

    # 修改forward_features方法，移除全局平均池化
    def forward_features(self, x):
        """特征提取前向传播"""
        x = self.patch_embed(x)  # 图像嵌入

        # 通过所有层
        for layer in self.layers:
            x = layer(x)

        # 特征投影和归一化，但不移除空间维度
        x = self.proj(x)  # 投影到更高维度
        x = self.norm(x)  # 批归一化
        x = self.swish(x)  # 激活

        # 移除全局平均池化，保留空间信息
        # x = self.avgpool(x)  # 这行代码导致了特征被压缩为1x1
        return x

    def forward(self, x):
        """完整模型前向传播"""
        x = self.forward_features(x)  # 提取特征
        # 移除分类头和展平操作，因为在YOLO中不需要
        # x = self.head(x).flatten(1)  # 分类并展平
        return x

# 模型变体定义
@register_model
def MALA_T(args=None):
    """MALA-Tiny模型变体"""
    model = MALA(
        embed_dims=[64, 128, 256, 512],
        depths=[2, 2, 6, 2],
        num_heads=[1, 2, 4, 8],
        mlp_ratios=[3.5, 3.5, 3.5, 3.5],
        drop_path_rate=0.1,
        projection=2048,
        layerscales=[True, True, True, True],
        layer_init_values=[1, 1, 1, 1]
    )
    model.default_cfg = _cfg()
    return model

@register_model
def MALA_S(args=None):
    """MALA-Small模型变体"""
    model = MALA(
        embed_dims=[64, 128, 320, 512],
        depths=[3, 5, 9, 3],
        num_heads=[1, 2, 5, 8],
        mlp_ratios=[3.5, 3.5, 3.5, 3.5],
        drop_path_rate=0.15,
        projection=2048,
        layerscales=[True, True, True, True],
        layer_init_values=[1, 1, 1, 1]
    )
    model.default_cfg = _cfg()
    return model

@register_model
def MALA_B(args=None):
    """MALA-Base模型变体"""
    model = MALA(
        embed_dims=[96, 192, 384, 512],
        depths=[4, 6, 12, 6],
        num_heads=[1, 2, 6, 8],
        mlp_ratios=[3.5, 3.5, 3.5, 3.5],
        drop_path_rate=0.4,
        projection=2048,
        layerscales=[True, True, True, True],
        layer_init_values=[1, 1, 1e-6, 1e-6]
    )
    model.default_cfg = _cfg()
    return model

@register_model
def MALA_L(args=None):
    """MALA-Large模型变体"""
    model = MALA(
        embed_dims=[96, 192, 448, 640],
        depths=[4, 7, 19, 8],
        num_heads=[1, 2, 7, 10],
        mlp_ratios=[3.5, 3.5, 3.5, 3.5],
        drop_path_rate=0.55,
        projection=2560,
        layerscales=[True, True, True, True],
        layer_init_values=[1e-6, 1e-6, 1e-6, 1e-6]
    )
    model.default_cfg = _cfg()
    return model

