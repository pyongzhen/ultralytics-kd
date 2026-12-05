#coding=gb2312
import torch
import torch.nn as nn
from torch.nn import init
from .conv import Conv

class AGCA(nn.Module):
    def __init__(self, in_channel, ratio):
        super(AGCA, self).__init__()
        hide_channel = in_channel // ratio
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(in_channel, hide_channel, kernel_size=1, bias=False)
        self.softmax = nn.Softmax(dim=2)  # 更规范写法：dim=2
        
        # 修改这里：使用 register_buffer 注册 A0，使其可以随模型迁移设备
        self.register_buffer('A0', torch.eye(hide_channel))  # ? 关键改动
        
        # A2 已经是 Parameter，无需更改
        self.A2 = nn.Parameter(torch.zeros((hide_channel, hide_channel)), requires_grad=True)
        init.constant_(self.A2, 1e-6)
        
        self.conv2 = nn.Conv1d(1, 1, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(1, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.conv4 = nn.Conv2d(hide_channel, in_channel, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv1(y)
        B, C, _, _ = y.size()
        y = y.flatten(2).transpose(1, 2)  # [B, C, 1] -> [B, C]

        A1 = self.softmax(self.conv2(y))  # [B, 1, C]
        A1 = A1.expand(B, C, C)           # [B, C, C]

        # 现在 A0 和 A2 都在与 x 相同的设备上了
        A = (self.A0 * A1) + self.A2      # [C, C] * [B, C, C] + [C, C] => broadcast OK

        y = torch.matmul(y, A)            # [B, C] x [C, C] => [B, C]
        y = self.relu(self.conv3(y))      # [B, 1, C]
        y = y.transpose(1, 2).view(-1, C, 1, 1)  # [B, C, 1, 1]
        y = self.sigmoid(self.conv4(y))   # [B, in_channel, 1, 1]

        return x * y

class PSAAGCA(nn.Module):
    def __init__(self, c1, c2, e=0.5):
        """初始化PSA模块，融合AGCA注意力机制"""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        # 使用AGCA作为注意力机制，替代原来的Attention模块
        self.attn = AGCA(self.c, ratio=16)  # 使用AGCA模块
        self.ffn = nn.Sequential(
            Conv(self.c, self.c * 2, 1),
            Conv(self.c * 2, self.c, 1, act=False)
        )

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)  # 使用AGCA进行注意力处理
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))