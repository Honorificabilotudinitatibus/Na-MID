import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention."""
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowAttention(nn.Module):
    """Window attention for large spatial feature maps."""
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, M, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(0) == 0, -100.0)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """Feed-forward MLP."""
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


def window_partition(x, window_size):
    """Partition feature map into non-overlapping windows."""
    B, H, W, C = x.shape
    
    # Pad H, W so they are divisible by window_size
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        H, W = H + pad_h, W + pad_w
    
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, H, W


def window_reverse(windows, window_size, H, W):
    """Merge windows back to a feature map."""
    # Window grid size
    num_windows_h = H // window_size
    num_windows_w = W // window_size
    num_windows = num_windows_h * num_windows_w
    
    # Batch size
    B = windows.shape[0] // num_windows
    
    # Merge windows
    x = windows.view(B, num_windows_h, num_windows_w, window_size, window_size, windows.shape[-1])
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, windows.shape[-1])
    return x


class LiteTransformerBlock(nn.Module):
    """Lightweight transformer block (window attention + MLP)."""
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = nn.Identity() if drop_path <= 0. else nn.Dropout(drop_path)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "feature map size and H, W are not match"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows)

        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class LiteTransformerBlockV2(nn.Module):
    """Lighter block: global multi-head self-attention + MLP."""
    def __init__(self, dim, num_heads=8, mlp_ratio=4., qkv_bias=False, 
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, 
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = MultiHeadSelfAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, 
            attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = nn.Identity() if drop_path <= 0. else nn.Dropout(drop_path)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, 
                      act_layer=act_layer, drop=drop)

    def forward(self, x):
        # Self-attn + residual
        x = x + self.drop_path(self.attn(self.norm1(x)))
        # FFN + residual
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class LiteTransformerBlockEfficient(nn.Module):
    """Efficient window-attention block for medical segmentation."""
    def __init__(self, dim, num_heads=8, window_size=7, mlp_ratio=4., 
                 qkv_bias=True, drop=0., attn_drop=0., drop_path=0., 
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio

        # Lighter attention path
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(window_size, window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = nn.Identity() if drop_path <= 0. else nn.Dropout(drop_path)
        self.norm2 = norm_layer(dim)
        
        # Smaller MLP hidden dim
        mlp_hidden_dim = int(dim * mlp_ratio * 0.5)  # fewer MLP params
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, 
                      act_layer=act_layer, drop=drop)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "feature map size and H, W are not match"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Original spatial size before padding
        orig_H, orig_W = H, W
        
        # Window partition (pads internally if needed)
        x_windows, padded_H, padded_W = window_partition(x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # Window attention
        attn_windows = self.attn(x_windows)

        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        x = window_reverse(attn_windows, self.window_size, padded_H, padded_W)
        
        # Crop back if padded
        if padded_H != orig_H or padded_W != orig_W:
            x = x[:, :orig_H, :orig_W, :]
        
        x = x.contiguous().view(B, orig_H * orig_W, C)

        # Residual
        x = shortcut + self.drop_path(x)
        
        # FFN + residual
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


# Factory for Lite Transformer blocks
def create_lite_transformer_block(block_type='standard', **kwargs):
    """
    Build a Lite Transformer block by name.

    Args:
        block_type: 'standard', 'v2', 'efficient'
        **kwargs: passed to the chosen block class
    """
    if block_type == 'standard':
        return LiteTransformerBlock(**kwargs)
    elif block_type == 'v2':
        return LiteTransformerBlockV2(**kwargs)
    elif block_type == 'efficient':
        return LiteTransformerBlockEfficient(**kwargs)
    else:
        raise ValueError(f"Unknown block_type: {block_type}")


if __name__ == "__main__":
    # Smoke tests
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Testing LiteTransformerBlock...")
    x = torch.randn(2, 49, 96).to(device)  # B=2, H*W=7*7=49, C=96
    block = LiteTransformerBlock(dim=96, num_heads=8, window_size=7).to(device)
    output = block(x, H=7, W=7)
    print(f"in: {x.shape}, out: {output.shape}")
    
    print("\nTesting LiteTransformerBlockV2...")
    x = torch.randn(2, 49, 96).to(device)
    block_v2 = LiteTransformerBlockV2(dim=96, num_heads=8).to(device)
    output_v2 = block_v2(x)
    print(f"in: {x.shape}, out: {output_v2.shape}")
    
    print("\nTesting LiteTransformerBlockEfficient...")
    x = torch.randn(2, 49, 96).to(device)
    block_eff = LiteTransformerBlockEfficient(dim=96, num_heads=8, window_size=7).to(device)
    output_eff = block_eff(x, H=7, W=7)
    print(f"in: {x.shape}, out: {output_eff.shape}")
    
    print("\nAll smoke tests done.")
