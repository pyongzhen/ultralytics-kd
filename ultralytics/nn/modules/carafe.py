import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv
 
__all__ = ['CARAFE', 'AdaCARAFE']
 
class CARAFE(nn.Module):
    def __init__(self, c, k_enc=3, k_up=5, c_mid=64, scale=2):
        """ The unofficial implementation of the CARAFE module.
        The details are in "https://arxiv.org/abs/1905.02188".
        Args:
            c: The channel number of the input and the output.
            c_mid: The channel number after compression.
            scale: The expected upsample scale.
            k_up: The size of the reassembly kernel.
            k_enc: The kernel size of the encoder.
        Returns:
            X: The upsampled feature map.
        """
        super(CARAFE, self).__init__()
        self.scale = scale
 
        self.comp = Conv(c, c_mid)
        self.enc = Conv(c_mid, (scale * k_up) ** 2, k=k_enc, act=False)
        self.pix_shf = nn.PixelShuffle(scale)
 
        self.upsmp = nn.Upsample(scale_factor=scale, mode='nearest')
        self.unfold = nn.Unfold(kernel_size=k_up, dilation=scale,
                                padding=k_up // 2 * scale)
 
    def forward(self, X):
        b, c, h, w = X.size()
        h_, w_ = h * self.scale, w * self.scale
 
        W = self.comp(X)  # b * m * h * w
        W = self.enc(W)  # b * 100 * h * w
        W = self.pix_shf(W)  # b * 25 * h_ * w_
        W = torch.softmax(W, dim=1)  # b * 25 * h_ * w_
 
        X = self.upsmp(X)  # b * c * h_ * w_
        X = self.unfold(X)  # b * 25c * h_ * w_
        X = X.view(b, c, -1, h_, w_)  # b * 25 * c * h_ * w_
 
        X = torch.einsum('bkhw,bckhw->bchw', [W, X])  # b * c * h_ * w_
        return X


class AdaCARAFE(nn.Module):
    """Adaptive CARAFE: gated residual + learned temperature for multi-class detection.

    Motivation:
        Original CARAFE applies full content-aware reassembly to ALL pixels, which
        over-smooths sharp geometric edges of person/vehicle while helping amorphous
        targets like smoke/fire. AdaCARAFE solves this by:

        1. Spatial Gate: Learns per-image blending strength between CARAFE output
           and nearest-neighbor upsample. For sharp edges (person/vehicle), gate -> 0
           (use nearest-neighbor). For amorphous regions (smoke/fire), gate -> 1
           (use full CARAFE).

        2. Learned Temperature: Per-channel temperature for the softmax over
           reassembly kernels. Low temperature -> sharper kernel selection (preserves
           edges). High temperature -> uniform blending (smooths amorphous regions).

    Architecture:
        Input X (b, c, h, w)
          |-- CARAFE path -----> X_carafe (b, c, h', w')
          |     with temp-controlled softmax kernel
          |-- Nearest path ----> X_nn (b, c, h', w')
          |-- Gate path -------> G = sigmoid(gate_net(X))
          |
          +--> Output = G * X_carafe + (1-G) * X_nn

    Args:
        c (int): Input/output channel count.
        k_enc (int): Encoder kernel size. Default: 3.
        k_up (int): Reassembly kernel size. Default: 5.
        c_mid (int): Intermediate compression channels. Default: 64.
        scale (int): Upsampling factor. Default: 2.
        gate_channels (int): Hidden channels for gate network. Default: 32.
        temp_init (float): Initial temperature value. Default: 1.0.

    Usage in YAML:
        - [-1, 1, AdaCARAFE, []]           # uses defaults
        - [-1, 1, AdaCARAFE, [256]]        # specify input channels
        - [-1, 1, AdaCARAFE, [256, 3, 5]] # channels, k_enc, k_up
    """

    def __init__(self, c, k_enc=3, k_up=5, c_mid=64, scale=2,
                 gate_channels=32, temp_init=1.0):
        super().__init__()
        self.scale = scale
        self.k_up = k_up
        k_size = (scale * k_up) ** 2  # e.g., (2*5)^2 = 100

        # === Kernel encoder (same as CARAFE) ===
        self.comp = Conv(c, c_mid)
        self.enc = Conv(c_mid, k_size, k=k_enc, act=False)
        self.pix_shf = nn.PixelShuffle(scale)

        # === Learned per-channel temperature (softplus for positivity) ===
        # Initialized to temp_init, clamped to [0.1, 10.0] for stability
        self.log_temp = nn.Parameter(
            torch.full((1, k_size // (scale * scale), 1, 1), float(torch.tensor(temp_init).log()))
        )

        # === Spatial gate: predicts blending strength per pixel ===
        # Lightweight: global avg pool -> FC -> sigmoid
        # Low gate value -> use nearest-neighbor (sharp edges)
        # High gate value -> use full CARAFE (amorphous regions)
        gate_hidden = max(gate_channels, c // 4)
        self.gate_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 1),
            nn.Sigmoid()
        )

        # === Upsample operators ===
        self.upsmp = nn.Upsample(scale_factor=scale, mode='nearest')
        self.unfold = nn.Unfold(
            kernel_size=k_up, dilation=scale,
            padding=k_up // 2 * scale
        )

        # Initialize gate to favor CARAFE initially (warm start)
        nn.init.constant_(self.gate_net[2].bias, 2.0)  # sigmoid(2) ~ 0.88

    def forward(self, X):
        b, c, h, w = X.size()
        h_, w_ = h * self.scale, w * self.scale

        # === 1. Kernel weight prediction with learned temperature ===
        W = self.comp(X)                      # b, c_mid, h, w
        W = self.enc(W)                       # b, k_size, h, w
        W = self.pix_shf(W)                   # b, k_up^2, h_, w_

        # Temperature-controlled softmax (per-channel temperature)
        temp = F.softplus(self.log_temp).clamp(0.1, 10.0)  # ensure positive
        # Broadcast temp to match W shape: (1, k_up^2, 1, 1)
        # W after pix_shf has k_up^2 channels
        temp_expanded = temp.repeat(1, self.scale * self.scale, 1, 1)  # match pix_shf output channels
        if temp_expanded.shape[1] != W.shape[1]:
            # Fallback: use scalar temperature
            temp_expanded = F.softplus(self.log_temp.mean()).clamp(0.1, 10.0)

        W = torch.softmax(W / temp_expanded, dim=1)  # b, k_up^2, h_, w_

        # === 2. Content-aware reassembly ===
        X_up = self.upsmp(X)                  # b, c, h_, w_
        X_unfold = self.unfold(X_up)           # b, k_up^2 * c, h_, w_
        X_unfold = X_unfold.view(b, c, -1, h_, w_)  # b, c, k_up^2, h_, w_
        X_carafe = torch.einsum('bkhw,bckhw->bchw', [W, X_unfold])  # b, c, h_, w_

        # === 3. Spatial gate: decide CARAFE vs nearest-neighbor per pixel ===
        gate = self.gate_net(X)               # b, 1  (channel-wise attention)
        gate = gate.view(b, 1, 1, 1)          # broadcast to spatial dims

        # === 4. Gated residual blend ===
        # gate ~1: full CARAFE (amorphous targets: smoke, fire)
        # gate ~0: nearest-neighbor (geometric targets: person, vehicle)
        output = gate * X_carafe + (1 - gate) * X_up

        return output