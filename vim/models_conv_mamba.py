# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import torch
import torch.nn as nn
from functools import partial

from timm.models.vision_transformer import _cfg
from timm.models.registry import register_model
from timm.models.layers import trunc_normal_, lecun_normal_
from timm.models.layers import DropPath, to_2tuple

import math

from mamba_ssm.modules.mamba_simple import Mamba

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


__all__ = [
    'conv_mamba_tiny', 'conv_mamba_small', 'conv_mamba_base',
]

# Small constant to avoid division by zero in fast normalised fusion
_FUSION_EPS = 1e-6


# ---------------------------------------------------------------------------
# Weight initialisation helpers (reused from models_mamba.py)
# ---------------------------------------------------------------------------

def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,
):
    """GPT-2-style weight initialisation with prenorm residual rescaling."""
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


def segm_init_weights(m):
    """Segmentation-style weight initialisation (lecun for Conv, truncnorm for Linear)."""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        lecun_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


# ---------------------------------------------------------------------------
# Patch Embedding
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Non-overlapping patch embedding via a single strided Conv2d.

    Parameters
    ----------
    img_size  : int   Input image side length (assumed square).
    patch_size: int   Patch side length (``stride == patch_size``).
    in_chans  : int   Number of input channels.
    embed_dim : int   Output embedding dimension.
    norm_layer: callable, optional  Normalisation constructor.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 96,
        norm_layer=None,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], (
            f"Input image size ({H}×{W}) does not match model "
            f"({self.img_size[0]}×{self.img_size[1]})."
        )
        x = self.proj(x)                               # (B, embed_dim, H_p, W_p)
        B, C_out, H_p, W_p = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H_p * W_p, C_out)  # (B, N, C)
        x = self.norm(x)
        return x, H_p, W_p


# ---------------------------------------------------------------------------
# Down Sampling
# ---------------------------------------------------------------------------

class DownSample(nn.Module):
    """2× spatial downsampling with channel expansion, followed by LayerNorm.

    Uses ``Conv2d(in_dim, out_dim, kernel_size=2, stride=2)``.
    """

    def __init__(self, in_dim: int, out_dim: int, norm_epsilon: float = 1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2)
        self.norm = nn.LayerNorm(out_dim, eps=norm_epsilon)

    def forward(self, x, H: int, W: int):
        """
        Parameters
        ----------
        x : Tensor  shape (B, H*W, C)
        H, W : int  Current spatial dimensions.

        Returns
        -------
        x    : Tensor  shape (B, H//2 * W//2, out_dim)
        H_new, W_new : int
        """
        B, N, C = x.shape
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)
        x = self.conv(x)                                               # (B, out_dim, H/2, W/2)
        B, C_new, H_new, W_new = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H_new * W_new, C_new)   # (B, N/4, out_dim)
        x = self.norm(x)
        return x, H_new, W_new


# ---------------------------------------------------------------------------
# Zigzag scan utilities
# ---------------------------------------------------------------------------

def _horizontal_zigzag_indices(H: int, W: int):
    """水平之字形扫描索引 (Horizontal zigzag scan indices).

    Even rows go left→right; odd rows go right→left.
    Returns a Python list of length H*W.
    """
    indices = []
    for i in range(H):
        row = list(range(i * W, (i + 1) * W))
        if i % 2 == 1:
            row = row[::-1]
        indices.extend(row)
    return indices


def _vertical_zigzag_indices(H: int, W: int):
    """垂直之字形扫描索引 (Vertical zigzag scan indices).

    Even columns go top→bottom; odd columns go bottom→top.
    Column-major traversal order.
    Returns a Python list of length H*W.
    """
    indices = []
    for j in range(W):
        col = [i * W + j for i in range(H)]
        if j % 2 == 1:
            col = col[::-1]
        indices.extend(col)
    return indices


def _inverse_permutation(indices):
    """Compute the inverse of a permutation given as a Python list of ints."""
    inv = [0] * len(indices)
    for dst, src in enumerate(indices):
        inv[src] = dst
    return inv


# ---------------------------------------------------------------------------
# Spatial Attention Module (SAM)
# ---------------------------------------------------------------------------

class SAM(nn.Module):
    """空间注意力模块 (Spatial Attention Module).

    Given a spatial feature map ``x`` of shape ``(B, H, W, C)``:
    1. Channel-wise global max-pool and avg-pool → concatenate → (B, 2, H, W)
    2. 7×7 conv → Sigmoid → attention weight (B, 1, H, W)
    3. Elementwise-multiply with input to produce attention-weighted output.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor  shape (B, H, W, C)

        Returns
        -------
        Tensor  shape (B, H, W, C)  attention-weighted feature
        """
        # (B, H, W, C) → (B, C, H, W) for pooling
        x_perm = x.permute(0, 3, 1, 2)                              # (B, C, H, W)
        max_pool = x_perm.max(dim=1, keepdim=True)[0]               # (B, 1, H, W)
        avg_pool = x_perm.mean(dim=1, keepdim=True)                  # (B, 1, H, W)
        descriptor = torch.cat([max_pool, avg_pool], dim=1)          # (B, 2, H, W)
        attn = self.sigmoid(self.conv(descriptor))                   # (B, 1, H, W)
        out = x_perm * attn                                          # (B, C, H, W)
        return out.permute(0, 2, 3, 1)                               # (B, H, W, C)


# ---------------------------------------------------------------------------
# MASSM: Multi-directional Adaptive Fusion SSM
# ---------------------------------------------------------------------------

class MASSM(nn.Module):
    """多方向自适应融合SSM (Multi-directional Adaptive Fusion SSM).

    Performs four parallel zigzag-scan SSM branches followed by spatial
    attention and fast normalised fusion.

    Parameters
    ----------
    dim    : int   Feature/channel dimension.
    d_state: int   SSM state dimension passed to each Mamba block.
    """

    def __init__(self, dim: int, d_state: int = 16):
        super().__init__()

        # 四个独立参数的 Mamba SSM 块 (four independent Mamba SSM blocks)
        self.ssm_h  = Mamba(d_model=dim, d_state=d_state)   # horizontal zigzag
        self.ssm_rh = Mamba(d_model=dim, d_state=d_state)   # reverse horizontal
        self.ssm_v  = Mamba(d_model=dim, d_state=d_state)   # vertical zigzag
        self.ssm_rv = Mamba(d_model=dim, d_state=d_state)   # reverse vertical

        # 每个分支独立的空间注意力模块 (independent SAM per branch)
        self.sam_h  = SAM()
        self.sam_rh = SAM()
        self.sam_v  = SAM()
        self.sam_rv = SAM()

        # 快速归一化融合的可学习权重 (learnable fusion scalars)
        self.fusion_weights = nn.Parameter(torch.ones(4))

        # 缓存扫描索引以避免重复计算 (index cache to avoid recomputation)
        self._index_cache: dict = {}

    def _get_indices(self, H: int, W: int, device):
        """Return (fwd_indices, inv_indices) tensors for all four scan directions,
        retrieved from cache or computed on the first call for a given (H, W).
        """
        key = (H, W)
        if key not in self._index_cache:
            idx_h  = _horizontal_zigzag_indices(H, W)
            idx_rh = idx_h[::-1]
            idx_v  = _vertical_zigzag_indices(H, W)
            idx_rv = idx_v[::-1]

            inv_h  = _inverse_permutation(idx_h)
            inv_rh = _inverse_permutation(idx_rh)
            inv_v  = _inverse_permutation(idx_v)
            inv_rv = _inverse_permutation(idx_rv)

            self._index_cache[key] = (
                torch.tensor(idx_h,  dtype=torch.long),
                torch.tensor(inv_h,  dtype=torch.long),
                torch.tensor(idx_rh, dtype=torch.long),
                torch.tensor(inv_rh, dtype=torch.long),
                torch.tensor(idx_v,  dtype=torch.long),
                torch.tensor(inv_v,  dtype=torch.long),
                torch.tensor(idx_rv, dtype=torch.long),
                torch.tensor(inv_rv, dtype=torch.long),
            )

        cached = self._index_cache[key]
        return tuple(t.to(device) for t in cached)

    def _branch_forward(self, x, ssm, sam, fwd_idx, inv_idx, H, W):
        """Process a single scan branch.

        Parameters
        ----------
        x       : Tensor  (B, N, C) original sequence
        ssm     : Mamba   independent SSM for this branch
        sam     : SAM     spatial attention for this branch
        fwd_idx : Tensor  (N,)  permutation for this scan direction
        inv_idx : Tensor  (N,)  inverse permutation

        Returns
        -------
        Tensor  (B, N, C)  attention-weighted spatial feature (flat)
        """
        B, N, C = x.shape
        # 1. 序列重排 (reorder sequence according to scan direction)
        x_scan = x[:, fwd_idx, :]                                   # (B, N, C)
        # 2. SSM 提取 (SSM feature extraction)
        x_ssm = ssm(x_scan)                                         # (B, N, C)
        # 3. 逆重排恢复空间顺序 (restore to original spatial order)
        x_restore = x_ssm[:, inv_idx, :]                            # (B, N, C)
        # 4. reshape 成空间图，送入 SAM (reshape to 2-D map for SAM)
        x_2d = x_restore.reshape(B, H, W, C)                       # (B, H, W, C)
        x_att = sam(x_2d)                                           # (B, H, W, C)
        return x_att.reshape(B, N, C)                               # (B, N, C)

    def forward(self, x, H: int, W: int):
        """
        Parameters
        ----------
        x    : Tensor  (B, N, C)  flattened patch embeddings, N = H*W
        H, W : int     Spatial dimensions of the feature map.

        Returns
        -------
        Tensor  (B, N, C)  fused multi-direction features
        """
        (idx_h, inv_h, idx_rh, inv_rh,
         idx_v, inv_v, idx_rv, inv_rv) = self._get_indices(H, W, x.device)

        # 四方向并行分支 (four directional branches)
        out_h  = self._branch_forward(x, self.ssm_h,  self.sam_h,  idx_h,  inv_h,  H, W)
        out_rh = self._branch_forward(x, self.ssm_rh, self.sam_rh, idx_rh, inv_rh, H, W)
        out_v  = self._branch_forward(x, self.ssm_v,  self.sam_v,  idx_v,  inv_v,  H, W)
        out_rv = self._branch_forward(x, self.ssm_rv, self.sam_rv, idx_rv, inv_rv, H, W)

        # 快速归一化融合 (fast normalised fusion)
        # w_i ≥ 0 via ReLU, then normalise so ∑ w_i = 1
        w = torch.relu(self.fusion_weights)                          # (4,) non-negative
        w = w / (w.sum() + _FUSION_EPS)                             # normalised weights
        out = w[0] * out_h + w[1] * out_rh + w[2] * out_v + w[3] * out_rv

        return out                                                   # (B, N, C)


# ---------------------------------------------------------------------------
# MLP helper
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Two-layer MLP with GELU activation used inside ConvMASSMBlock."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


# ---------------------------------------------------------------------------
# Conv-MASSM Block
# ---------------------------------------------------------------------------

class ConvMASSMBlock(nn.Module):
    """Conv-MASSM 基本块 (Conv-MASSM building block).

    Structure:
        x → DWConv(x) + x         # local feature enhancement (residual)
          → LayerNorm → MASSM     # multi-direction SSM (residual)
          → LayerNorm → MLP       # feed-forward (residual)
          → DropPath applied to both MASSM and MLP branches

    Parameters
    ----------
    dim           : int    Channel dimension.
    d_state       : int    SSM state size.
    mlp_ratio     : float  MLP hidden-to-input dimension ratio.
    drop_path     : float  Stochastic depth drop probability.
    norm_epsilon  : float  LayerNorm epsilon.
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        norm_epsilon: float = 1e-5,
    ):
        super().__init__()
        # 深度可分离卷积 (depthwise separable convolution for local context)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim, eps=norm_epsilon)
        self.massm = MASSM(dim, d_state=d_state)
        self.norm2 = nn.LayerNorm(dim, eps=norm_epsilon)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, H: int, W: int):
        """
        Parameters
        ----------
        x    : Tensor  (B, N, C)  flattened feature sequence, N = H*W
        H, W : int     Spatial dimensions.

        Returns
        -------
        Tensor  (B, N, C)
        """
        B, N, C = x.shape

        # --- DWConv 局部特征增强 (local feature enhancement via depth-wise conv) ---
        x_2d = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)
        x_conv = self.dwconv(x_2d).permute(0, 2, 3, 1).reshape(B, N, C)  # (B, N, C)
        x = x + x_conv                                                     # residual

        # --- LayerNorm + MASSM 残差 (MASSM with residual connection) ---
        x = x + self.drop_path(self.massm(self.norm1(x), H, W))

        # --- LayerNorm + MLP 残差 (MLP with residual connection) ---
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


# ---------------------------------------------------------------------------
# ConvMamba: Hierarchical Classification Model
# ---------------------------------------------------------------------------

class ConvMamba(nn.Module):
    """Conv-Mamba 层次化分类模型 (Hierarchical classification model).

    Four-stage pyramid architecture:
        Image → PatchEmbed (H/4 × W/4 × C1)
              → Stage 1 (ConvMASSMBlock × depths[0])
              → DownSample  → Stage 2 (H/8  × W/8  × C2)
              → DownSample  → Stage 3 (H/16 × W/16 × C3)
              → DownSample  → Stage 4 (H/32 × W/32 × C4)
              → Global AvgPool → Linear classifier

    Parameters
    ----------
    img_size       : int    Input image resolution (square assumed).
    in_chans       : int    Number of input channels.
    num_classes    : int    Number of output classes.
    patch_size     : int    Patch size for initial embedding.
    embed_dims     : list   Channel dimensions [C1, C2, C3, C4].
    depths         : list   Number of ConvMASSMBlocks per stage.
    d_state        : int    Mamba SSM state dimension.
    drop_rate      : float  Dropout rate (unused in base; reserved).
    drop_path_rate : float  Maximum stochastic depth rate.
    mlp_ratio      : float  MLP expansion ratio.
    norm_epsilon   : float  LayerNorm epsilon.
    """

    def __init__(
        self,
        img_size: int = 224,
        in_chans: int = 3,
        num_classes: int = 1000,
        patch_size: int = 4,
        embed_dims=None,
        depths=None,
        d_state: int = 16,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        mlp_ratio: float = 4.0,
        norm_epsilon: float = 1e-5,
        **kwargs,
    ):
        super().__init__()
        if embed_dims is None:
            embed_dims = [96, 192, 384, 768]
        if depths is None:
            depths = [2, 2, 6, 2]

        self.num_classes = num_classes
        self.num_stages = len(depths)
        self.embed_dims = embed_dims

        # --- Patch Partition 分块嵌入 ---
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dims[0],
            norm_layer=partial(nn.LayerNorm, eps=norm_epsilon),
        )

        # --- 余弦衰减随机深度 (cosine-decay stochastic depth schedule) ---
        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        # --- 各阶段 ConvMASSMBlock 堆叠 ---
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cur = 0
        for i in range(self.num_stages):
            stage = nn.ModuleList([
                ConvMASSMBlock(
                    dim=embed_dims[i],
                    d_state=d_state,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[cur + j],
                    norm_epsilon=norm_epsilon,
                )
                for j in range(depths[i])
            ])
            self.stages.append(stage)
            cur += depths[i]
            if i < self.num_stages - 1:
                self.downsamples.append(
                    DownSample(embed_dims[i], embed_dims[i + 1], norm_epsilon=norm_epsilon)
                )

        # --- 输出 Norm 与分类头 (output norm and classification head) ---
        self.norm = nn.LayerNorm(embed_dims[-1], eps=norm_epsilon)
        self.head = nn.Linear(embed_dims[-1], num_classes) if num_classes > 0 else nn.Identity()

        # --- 权重初始化 ---
        self.patch_embed.apply(segm_init_weights)
        self.head.apply(segm_init_weights)
        self.apply(
            partial(
                _init_weights,
                n_layer=total_depth,
            )
        )

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward_features(self, x):
        """Extract hierarchical features and return globally-pooled vector."""
        x, H, W = self.patch_embed(x)   # (B, N, C1)

        for i, stage in enumerate(self.stages):
            for block in stage:
                x = block(x, H, W)
            if i < self.num_stages - 1:
                x, H, W = self.downsamples[i](x, H, W)

        x = self.norm(x)                 # (B, N_last, C_last)
        x = x.mean(dim=1)               # global average pooling → (B, C_last)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


# ---------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------

@register_model
def conv_mamba_tiny(pretrained=False, **kwargs):
    """Conv-Mamba-Tiny: embed_dims=[96,192,384,768], depths=[2,2,6,2]."""
    model = ConvMamba(
        embed_dims=[96, 192, 384, 768],
        depths=[2, 2, 6, 2],
        **kwargs,
    )
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="to.do",
            map_location="cpu",
            check_hash=True,
        )
        model.load_state_dict(checkpoint["model"])
    return model


@register_model
def conv_mamba_small(pretrained=False, **kwargs):
    """Conv-Mamba-Small: embed_dims=[96,192,384,768], depths=[2,2,18,2]."""
    model = ConvMamba(
        embed_dims=[96, 192, 384, 768],
        depths=[2, 2, 18, 2],
        **kwargs,
    )
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="to.do",
            map_location="cpu",
            check_hash=True,
        )
        model.load_state_dict(checkpoint["model"])
    return model


@register_model
def conv_mamba_base(pretrained=False, **kwargs):
    """Conv-Mamba-Base: embed_dims=[128,256,512,1024], depths=[2,2,18,2]."""
    model = ConvMamba(
        embed_dims=[128, 256, 512, 1024],
        depths=[2, 2, 18, 2],
        **kwargs,
    )
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="to.do",
            map_location="cpu",
            check_hash=True,
        )
        model.load_state_dict(checkpoint["model"])
    return model
