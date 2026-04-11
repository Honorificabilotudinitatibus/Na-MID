""" Parts of the U-Net model """

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:  # default mid_channels to out_channels
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),  # first conv
            nn.BatchNorm2d(mid_channels),  # batch norm
            nn.ReLU(inplace=True),  # ReLU
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),  # second conv
            nn.BatchNorm2d(out_channels),  # batch norm
            nn.ReLU(inplace=True)  # ReLU
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),  # max pool /2
            DoubleConv(in_channels, out_channels)  # double conv
        )

    def forward(self, x):
        return self.maxpool_conv(x)




class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, out_channels,  
                kernel_size=2, 
                stride=2
            )
            self.conv = DoubleConv(out_channels * 2, out_channels) 
            
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class Up4(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels,  
                kernel_size=2, 
                stride=2
            )
            self.conv = DoubleConv(out_channels + in_channels, out_channels) 
            
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)
    

class ATConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),  
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.01, inplace=True),
            
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),  
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.01, inplace=True),
        )

        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, max(1, out_channels//8), 1),  
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, out_channels//8), out_channels, 1),
            nn.Sigmoid()
        )

        self.post_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout2d(0.1)
        )
        
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        x = self.conv(x)
        attn = self.attention(x)
        x = x * attn
        x = self.post_conv(x)
        return self.bn(x)
    
class Down_AT(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ATConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(x)
        return self.conv(x)
    
class Up_AT(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, 
            out_channels,  
            kernel_size=2, 
            stride=2
        )
        self.at_conv = ATConv(out_channels * 2, out_channels) 

    def forward(self, x1, x2):
        x1_up = self.up(x1)  
        diffY = x2.size()[2] - x1_up.size()[2]
        diffX = x2.size()[3] - x1_up.size()[3]
        x1_up = F.pad(x1_up, [
            diffX // 2, 
            diffX - diffX // 2,
            diffY // 2, 
            diffY - diffY // 2
        ])
        x = torch.cat([x2, x1_up], dim=1)
        return self.at_conv(x)


class DownsamplingFeatureBlock(nn.Module):
    """
    Basic feature processing block
    """
    def __init__(self, in_channels, dilation=1, dropout_rate=0.1):
        super(DownsamplingFeatureBlock, self).__init__()
        
        # 1x1 convolution with expanded channels
        self.conv1 = nn.Conv2d(in_channels, in_channels * 2, kernel_size=1)
        self.bn1 = nn.InstanceNorm2d(in_channels * 2)
        
        # Depthwise Separable Convolution
        self.depthwise = nn.Conv2d(
            in_channels*2, in_channels*2, kernel_size=3, 
            padding=1*dilation, dilation=dilation, groups=in_channels*2
        )
        self.bn2 = nn.InstanceNorm2d(in_channels * 2)
        
        # Point convolution (1x1 convolution)
        self.pointwise = nn.Conv2d(in_channels*2, in_channels*2, kernel_size=1)
        self.bn3 = nn.InstanceNorm2d(in_channels * 2)
        
        # Channel Attention Mechanism
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels*2, max(4, in_channels//8), kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(max(4, in_channels//8), in_channels*2, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Spatial Attention Mechanism
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # Compress the channel back to its original size
        self.conv2 = nn.Conv2d(in_channels*2, in_channels, kernel_size=1)
        self.bn4 = nn.InstanceNorm2d(in_channels)
        
        # dropout
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # SE block enhancement
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels//8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels//8, in_channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        identity = x
        
        # Feature extraction
        x = F.gelu(self.bn1(self.conv1(x)))
        
        # Depthwise Separable Convolution
        x = F.gelu(self.bn2(self.depthwise(x)))
        x = F.gelu(self.bn3(self.pointwise(x)))
        
        # Attention Mechanism
        channel_att = self.channel_attention(x)
        x = x * channel_att
        
        spatial_avg = torch.mean(x, dim=1, keepdim=True)
        spatial_att = self.spatial_attention(spatial_avg)
        x = x * spatial_att
        
        # Compression Channel
        x = self.conv2(x)
        x = self.bn4(x)
        
        # SE block weighting
        se_weight = self.se(x)
        x = x * se_weight
        
        # Residual Connection
        x = x + identity
        x = F.gelu(x)
        x = self.dropout(x)
        
        return x
    



class ParallelFeatureExtractor(nn.Module):
    """
    Parallel multi-scale feature extractor
    Contains three parallel branches, each branch consists of three DownsamplingFeatureBlocks
    Finally, the outputs of the three branches are fused

    Parameters:
    in_channels: number of input channels
    expansion: feature expansion multiple (default 1 means the output channel is the same as the input)
    block_configs: dilation configuration list for each branch
    """
    def __init__(self, in_channels, expansion=1, dropout_rate=0.1, 
                 residual=True, K=3, block_configs=None):
        super().__init__()
        self.out_channels = in_channels * expansion
        
        # 1) Normalize block_configs
        if block_configs is None:
            # Default multi-scale dilation pattern
            block_configs = [
                [1, 1, 1],   # small RF
                [1, 2, 4],   # medium RF
                [1, 4, 8]    # large RF
            ]
        elif not isinstance(block_configs, list):
            block_configs = [block_configs] * K  # repeat single config
        
        # Match branch count to configs
        actual_K = min(K, len(block_configs))
        self.K = actual_K
        
        # 2) Branch attention
        self.branch_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, max(4, in_channels//8)),
            nn.ReLU(),
            nn.Linear(max(4, in_channels//8), actual_K),
            nn.Softmax(dim=1)
        )
        
        # 3) Branches
        self.branches = nn.ModuleList()
        for i in range(actual_K):
            branch = SequentialFeatureBlocks(
                in_channels, 
                block_configs[i],  # dilation schedule
                dropout_rate,
                use_dynamic=True  # training compatibility
            )
            self.branches.append(branch)
        
        # 4) Fuse branches
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * actual_K, self.out_channels, kernel_size=1),
            nn.InstanceNorm2d(self.out_channels),
            nn.GELU()
        )
        
        # 5) Optional residual
        self.residual = residual
        if residual and in_channels != self.out_channels:
            self.residual_conv = nn.Sequential(
                nn.Conv2d(in_channels, self.out_channels, kernel_size=1),
                nn.InstanceNorm2d(self.out_channels)
            )
        else:
            self.residual_conv = None

    def forward(self, x):
        skip = x  # residual
        
        # Branch softmax weights
        branch_weights = self.branch_attention(x)  # [B, K]
        
        # Weighted branch outputs
        branch_outputs = []
        for i, branch in enumerate(self.branches):
            branch_out = branch(x)
            weight = branch_weights[:, i].view(-1, 1, 1, 1)  # broadcast
            weighted_out = weight * branch_out
            branch_outputs.append(weighted_out)
        
        # Concat + 1x1
        concat_features = torch.cat(branch_outputs, dim=1)
        fused_features = self.fusion(concat_features)
        
        # Residual add
        if self.residual:
            if self.residual_conv is not None:
                skip = self.residual_conv(skip)
            # Spatial alignment
            if skip.size() != fused_features.size():
                # Resize skip to fused size
                skip = F.interpolate(skip, size=fused_features.shape[2:], mode='nearest')
            fused_features = fused_features + skip
        
        return fused_features

# class ParallelFeatureExtractor(nn.Module):

#     def __init__(self, in_channels, expansion=1, block_configs=None, 
#                  dropout_rate=0.1, residual=True):
#         super(ParallelFeatureExtractor, self).__init__()
        
#         # Default configuration: small scale, medium scale, large scale
#         if block_configs is None:
#             block_configs = [
#                 [1, 1, 1],  # Small-scale branches (three consecutive identical blocks)
#                 [1, 2, 4],  # Mesoscale branching (increasing dilation rate)
#                 [1, 4, 8]   # Large-scale branches (larger dilation rate)
#             ]
            
#         self.out_channels = in_channels * expansion
#         self.residual = residual
        
#         # Create three parallel branches
#         self.branches = nn.ModuleList()
#         for branch_config in block_configs:
#             branch = SequentialFeatureBlocks(in_channels, branch_config, dropout_rate=dropout_rate)
#             self.branches.append(branch)
        
#         # Feature Fusion Layer - Adaptively Scaling Output
#         self.fusion_conv = nn.Sequential(
#             nn.Conv2d(in_channels * len(block_configs), in_channels, kernel_size=1),
#             nn.InstanceNorm2d(in_channels),
#             nn.GELU(),
#             nn.Conv2d(in_channels, self.out_channels, kernel_size=1),
#             nn.InstanceNorm2d(self.out_channels),
#             nn.GELU()
#         )
        
#         # Residual Connection Transformation Layer
#         if residual and in_channels != self.out_channels:
#             self.residual_conv = nn.Conv2d(in_channels, self.out_channels, kernel_size=1)
#         else:
#             self.residual_conv = None
    
#     def forward(self, x):
#         skip = x
        
#         # Parallel Processing
#         branch_outputs = [branch(x) for branch in self.branches]
        
#         # Splicing features
#         concat_features = torch.cat(branch_outputs, dim=1)
        
#         # Feature Fusion
#         fused_features = self.fusion_conv(concat_features)
        
#         # Residual Connection
#         if self.residual:
#             if self.residual_conv is not None:
#                 skip = self.residual_conv(skip)
#             fused_features = fused_features + skip
        
#         return fused_features

class SequentialFeatureBlocks(nn.Module):
    """Sequential downsampling blocks with basic validation."""
    def __init__(self, in_channels, block_config, dropout_rate=0.1, use_dynamic=None):
        """
        Args:
            in_channels: input channels
            block_config: list of dilation rates per block
            dropout_rate: dropout on each block
            use_dynamic: legacy flag (unused, kept for API compatibility)
        """
        super().__init__()
        self.blocks = nn.ModuleList()
        for dilation in block_config:
            if not isinstance(dilation, int):
                dilation = 1  # safe default

            self.blocks.append(
                DownsamplingFeatureBlock(in_channels, dilation, dropout_rate)
            )
    
    def forward(self, x):
        for block in self.blocks:
            # Expect NCHW
            if x.dim() != 4:
                raise ValueError(f"Expected 4D input, got {x.dim()}D")
            x = block(x)
        return x


# class SequentialFeatureBlocks(nn.Module):
#     """
#     Execute multiple feature blocks sequentially
#     """
#     def __init__(self, in_channels, block_config, dropout_rate=0.1):
#         """
#         block_config: Each element in the list is the dilation rate of the block
#         """
#         super(SequentialFeatureBlocks, self).__init__()
#         self.blocks = nn.ModuleList()
        
#         for dilation in block_config:
#             self.blocks.append(
#                 DownsamplingFeatureBlock(in_channels, dilation=dilation, dropout_rate=dropout_rate)
#             )
    
#     def forward(self, x):
#         for block in self.blocks:
#             x = block(x)
#         return x

class AttentionOrchestrationBottleneck(nn.Module):
    """
    Attention orchestration Bottleneck module
    Will be placed between down4 and up1 of UNet
    """
    def __init__(self, in_channels, num_blocks=4, 
                 dilations=[1, 2, 4, 8], dropout_rate=0.1,
                 expansion_ratio=1.0, routing_type='global'):
        """
        Parameters:
        in_channels: number of input channels
        num_blocks: number of attention blocks to stack
        dilations: list of dilation rates used by different experts
        dropout_rate: dropout rate
        expansion_ratio: channel expansion ratio
        routing_type: routing type ('global' or 'spatial')
        """
        super(AttentionOrchestrationBottleneck, self).__init__()

        if not dilations:
            raise ValueError("At least one expansion rate must be specified")
        self.dilations = dilations
        self.num_experts = len(dilations)
        self.routing_type = routing_type
        self.num_blocks = num_blocks
        self.expansion_ratio = expansion_ratio
        self.in_channels = in_channels
        mid_channels = int(in_channels * expansion_ratio)
        
        self.expert_pool = nn.ModuleList()
        for dilation in dilations:
            self.expert_pool.append(
                DownsamplingFeatureBlock(in_channels, dilation, dropout_rate)
            )
        
        # Routing Network
        if routing_type == 'global':
            # Global route: B -> [B, num_experts]
            self.router = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),     # Global Average Pooling
                nn.Conv2d(in_channels, max(4, in_channels//8), kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(4, in_channels//8), self.num_experts, kernel_size=1),
                nn.Softmax(dim=1)
            )
        else:  # spatial
            # Spatial routing: BxCxHxW -> Bx(num_experts)xHxW
            self.router = nn.Sequential(
                nn.Conv2d(in_channels, in_channels//4, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(in_channels//4, self.num_experts, kernel_size=1),
                nn.Softmax(dim=1)
            )
        
        # Channel adapter (if necessary)
        if expansion_ratio != 1.0:
            self.channel_adapter = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=1),
                nn.InstanceNorm2d(mid_channels),
                nn.GELU()
            )
            self.channel_reducer = nn.Conv2d(mid_channels, 
                                            in_channels, 
                                            kernel_size=1)
        else:
            self.channel_adapter = None
            self.channel_reducer = None
        
        # Feature Enhancement Layer (optional)
        self.feature_enhancer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(in_channels),
            nn.GELU(),
            nn.Dropout2d(dropout_rate)
        )
        
        # Route weight cache
        self.last_router_weights = None
    
    def forward(self, x):
        """Forward Propagation"""
        # Channel Adjustment
        if self.channel_adapter:
            x = self.channel_adapter(x)
        
        # Save the original input for residual connection
        identity = x

        expert_outputs = []
        for expert in self.expert_pool:
            expert_outputs.append(expert(x))

        router_weights = self.router(x)
        self.last_router_weights = router_weights 

        if self.routing_type == 'global':
            weights_global = router_weights.view(-1, self.num_experts, 1, 1)
            out = 0
            for i in range(self.num_experts):
                out += expert_outputs[i] * weights_global[:, i:i+1, :, :]
            
            out = out + identity
        
        else:  # spatial
            # [B, num_experts, H, W]
            weights_expanded = router_weights.unsqueeze(2)  # [B, num_experts, 1, H, W]
            expert_stack = torch.stack(expert_outputs, dim=1)  # [B, num_experts, C, H, W]
            out = torch.sum(expert_stack * weights_expanded, dim=1)
            out = out + identity  
        
        if self.channel_reducer:
            out = self.channel_reducer(out)
        
        out = self.feature_enhancer(out)
        
        return out
    
    def get_router_weights(self):
        """Get route weights for visualization"""
        return self.last_router_weights
    
    def __repr__(self):
        """Module Description"""
        return (f"AttentionOrchestrationBottleneck(in={self.in_channels}, "
                f"experts={self.num_experts}, blocks={self.num_blocks}, "
                f"dilations={self.dilations}, routing='{self.routing_type}')")
    
class EfficientBottleneck(nn.Module):
    """
    Efficient Bottleneck module without attention mechanisms
    More lightweight and faster than AttentionOrchestrationBottleneck
    Will be placed between down4 and up1 of UNet
    """
    def __init__(self, in_channels, num_blocks=4, 
                 dilations=[1, 2, 4, 8], dropout_rate=0.1,
                 expansion_ratio=1.0, routing_type='global'):
        """
        Parameters:
        in_channels: number of input channels
        num_blocks: number of feature blocks to stack
        dilations: list of dilation rates used by different experts
        dropout_rate: dropout rate
        expansion_ratio: channel expansion ratio
        routing_type: routing type ('global' or 'spatial')
        """
        super(EfficientBottleneck, self).__init__()

        if not dilations:
            raise ValueError("At least one expansion rate must be specified")
        self.dilations = dilations
        self.num_experts = len(dilations)
        self.routing_type = routing_type
        self.num_blocks = num_blocks
        self.expansion_ratio = expansion_ratio
        self.in_channels = in_channels
        mid_channels = int(in_channels * expansion_ratio)
        
        # Lightweight expert blocks - simplified version without attention
        self.expert_pool = nn.ModuleList()
        for dilation in dilations:
            self.expert_pool.append(
                self._create_lightweight_block(in_channels, dilation, dropout_rate)
            )
        
        # Simplified routing network - just global average pooling + linear
        if routing_type == 'global':
            # Global route: B -> [B, num_experts]
            self.router = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),     # Global Average Pooling
                nn.Flatten(),                 # Flatten to [B, C]
                nn.Linear(in_channels, self.num_experts),  # Simple linear layer
                nn.Softmax(dim=1)
            )
        else:  # spatial
            # Spatial routing: BxCxHxW -> Bx(num_experts)xHxW
            self.router = nn.Sequential(
                nn.Conv2d(in_channels, self.num_experts, kernel_size=1),  # 1x1 conv
                nn.Softmax(dim=1)
            )
        
        # Channel adapter (if necessary)
        if expansion_ratio != 1.0:
            self.channel_adapter = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=1),
                nn.BatchNorm2d(mid_channels),  # Use BatchNorm instead of InstanceNorm
                nn.ReLU(inplace=True)          # Use ReLU instead of GELU
            )
            self.channel_reducer = nn.Conv2d(mid_channels, 
                                            in_channels, 
                                            kernel_size=1)
        else:
            self.channel_adapter = None
            self.channel_reducer = None
        
        # Lightweight feature enhancement layer
        self.feature_enhancer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),      # Use BatchNorm instead of InstanceNorm
            nn.ReLU(inplace=True),            # Use ReLU instead of GELU
            nn.Dropout2d(dropout_rate)
        )
        
        # Route weight cache
        self.last_router_weights = None
    
    def _create_lightweight_block(self, in_channels, dilation, dropout_rate):
        """Create a lightweight feature processing block without attention"""
        return nn.Sequential(
            # 1x1 convolution for channel mixing
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            
            # Dilated convolution for spatial processing
            nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                      padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            
            # 1x1 convolution for channel restoration
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            
            # Dropout for regularization
            nn.Dropout2d(dropout_rate)
        )
    
    def forward(self, x):
        """Forward Propagation"""
        # Channel Adjustment
        if self.channel_adapter:
            x = self.channel_adapter(x)
        
        # Save the original input for residual connection
        identity = x

        # Process through expert blocks
        expert_outputs = []
        for expert in self.expert_pool:
            expert_outputs.append(expert(x))

        # Get routing weights
        router_weights = self.router(x)
        self.last_router_weights = router_weights 

        # Apply routing weights
        if self.routing_type == 'global':
            weights_global = router_weights.view(-1, self.num_experts, 1, 1)
            out = 0
            for i in range(self.num_experts):
                out += expert_outputs[i] * weights_global[:, i:i+1, :, :]
            
            out = out + identity
        
        else:  # spatial
            # [B, num_experts, H, W]
            weights_expanded = router_weights.unsqueeze(2)  # [B, num_experts, 1, H, W]
            expert_stack = torch.stack(expert_outputs, dim=1)  # [B, num_experts, C, H, W]
            out = torch.sum(expert_stack * weights_expanded, dim=1)
            out = out + identity  
        
        # Channel reduction if necessary
        if self.channel_reducer:
            out = self.channel_reducer(out)
        
        # Feature enhancement
        out = self.feature_enhancer(out)
        
        return out
    
    def get_router_weights(self):
        """Get route weights for visualization"""
        return self.last_router_weights
    
    def __repr__(self):
        """Module Description"""
        return (f"EfficientBottleneck(in={self.in_channels}, "
                f"experts={self.num_experts}, blocks={self.num_blocks}, "
                f"dilations={self.dilations}, routing='{self.routing_type}')")
    
    def get_complexity_info(self):
        """Get complexity information for comparison"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # Estimate FLOPs for input size 256x256
        input_size = 256
        flops = 0
        
        # Router FLOPs
        if self.routing_type == 'global':
            flops += self.in_channels * input_size * input_size  # Global average pooling
            flops += self.in_channels * self.num_experts  # Linear layer
        else:
            flops += self.in_channels * self.num_experts * input_size * input_size  # 1x1 conv
        
        # Expert blocks FLOPs
        for dilation in self.dilations:
            flops += self.in_channels * self.in_channels * input_size * input_size  # 1x1 conv
            flops += self.in_channels * self.in_channels * 9 * input_size * input_size  # 3x3 dilated conv
            flops += self.in_channels * self.in_channels * input_size * input_size  # 1x1 conv
        
        # Feature enhancer FLOPs
        flops += self.in_channels * self.in_channels * 9 * input_size * input_size  # 3x3 conv
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'estimated_flops': flops,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
        }


class MatrixNetwork(nn.Module):
    """
    3x3 grid of AttentionOrchestrationBottleneck modules (9 blocks).
    Multi-scale dilations per row; routing mixes block outputs.
    """
    def __init__(self, in_channels, num_blocks=4, dropout_rate=0.1, 
                 expansion_ratio=1.0, routing_type='spatial'):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_blocks = num_blocks
        self.dropout_rate = dropout_rate
        self.expansion_ratio = expansion_ratio
        self.routing_type = routing_type
        
        # Dilation schedule per spatial-frequency row
        self.dimension_configs = {
            'high': [1, 2, 4, 8],      # large receptive field
            'medium': [1, 2, 4, 4],    # medium RF
            'low': [1, 1, 2, 2]        # small RF
        }
        
        # 3x3 bottleneck cells
        self.matrix_blocks = nn.ModuleDict()
        for row in range(3):
            for col in range(3):
                dimension = self._get_dimension_by_row(row)
                block_name = f"block_{row}_{col}"
                self.matrix_blocks[block_name] = AttentionOrchestrationBottleneck(
                    in_channels=in_channels,
                    num_blocks=num_blocks,
                    dilations=self.dimension_configs[dimension],
                    dropout_rate=dropout_rate,
                    expansion_ratio=expansion_ratio,
                    routing_type=routing_type
                )
        
        # Legacy domain router (see DomainAwareRouter)
        self.domain_aware_router = DomainAwareRouter(
            in_channels=in_channels,
            num_blocks=9,  # 3x3 grid
            num_domains=4  # fundus:4, prostate:6
        )
        
        # Fuse 9 block outputs
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(in_channels * 9, in_channels, kernel_size=1),
            nn.InstanceNorm2d(in_channels),
            nn.GELU(),
            nn.Dropout2d(dropout_rate)
        )
        
        # Output head
        self.output_adapter = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(in_channels),
            nn.GELU()
        )
    
    def _get_dimension_by_row(self, row):
        """Map row index to dilation preset key."""
        if row == 0:
            return 'high'
        elif row == 1:
            return 'medium'
        else:
            return 'low'
    
    def forward(self, x, domain_id=None, external_routing_matrix=None):
        """
        Args:
            x: features [B, C, H, W]
            domain_id: domain id [B]
            external_routing_matrix: optional [B, 9, 9] mix weights
        """
        batch_size = x.size(0)
        
        # Seed each cell with the same tensor
        block_features = {}
        for row in range(3):
            for col in range(3):
                block_name = f"block_{row}_{col}"
                block_features[block_name] = x.clone()
        
        # Prefer external routing if given
        if external_routing_matrix is not None:
            routing_matrix = external_routing_matrix
        else:
            routing_matrix = self.domain_aware_router(x, domain_id)  # [B, 9, 9]
        
        # Message passing for a few steps
        for step in range(3):  # up to 3 propagation steps
            new_block_features = {}
            
            for row in range(3):
                for col in range(3):
                    block_name = f"block_{row}_{col}"
                    current_idx = row * 3 + col
                    
                    # Weighted sum of other cells
                    weighted_input = torch.zeros_like(x)
                    total_weight = 0
                    
                    for src_row in range(3):
                        for src_col in range(3):
                            src_idx = src_row * 3 + src_col
                            src_block_name = f"block_{src_row}_{src_col}"
                            
                            routing_weight = routing_matrix[:, current_idx, src_idx].view(-1, 1, 1, 1)
                            
                            weighted_input += routing_weight * block_features[src_block_name]
                            total_weight += routing_weight
                    
                    if total_weight.sum() > 0:
                        weighted_input = weighted_input / (total_weight + 1e-8)
                    
                    new_block_features[block_name] = self.matrix_blocks[block_name](weighted_input)
            
            block_features = new_block_features
        
        # Stack all cell outputs
        all_features = []
        for row in range(3):
            for col in range(3):
                block_name = f"block_{row}_{col}"
                all_features.append(block_features[block_name])
        
        concatenated_features = torch.cat(all_features, dim=1)
        fused_features = self.feature_fusion(concatenated_features)
        
        output = self.output_adapter(fused_features)
        
        return output, routing_matrix


class DomainAwareRouter(nn.Module):
    """
    Deprecated: use DomainFeatureBasedRouter (multi-scale / Gram).
    Stub returns identity routing for backward compatibility.
    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.num_blocks = kwargs.get('num_blocks', 9)
    
    def forward(self, x, domain_id=None):
        B = x.size(0)
        device = x.device
        return torch.eye(self.num_blocks, device=device).unsqueeze(0).expand(B, -1, -1)


class RoutingConstraints(nn.Module):
    """Stabilize routing matrices with identity / locality / row priors."""
    def __init__(self):
        super().__init__()
        
    def forward(self, routing_matrix):
        """
        Apply structural priors to routing_matrix.
        Args:
            routing_matrix: [B, 9, 9]
        Returns:
            constrained_matrix: [B, 9, 9]
        """
        try:
            batch_size = routing_matrix.size(0)
            device = routing_matrix.device
            
            # 1) Boost diagonal (self-links)
            identity_mask = torch.eye(9, device=device).unsqueeze(0)
            routing_matrix = routing_matrix * 0.7 + identity_mask * 0.3
            
            # 2) Neighbor prior
            adjacency_mask = self._create_adjacency_mask(device=device)
            routing_matrix = routing_matrix * 0.8 + adjacency_mask * 0.2
            
            # 3) Row-wise prior
            row_preference = self._create_row_preference_mask(device=device)
            routing_matrix = routing_matrix * 0.9 + row_preference * 0.1
            
            # 4) Renormalize rows
            routing_matrix = F.softmax(routing_matrix, dim=-1)
            
            return routing_matrix
            
        except Exception as e:
            print(f"RoutingConstraints failed: {e}")
            print(f"routing_matrix shape: {routing_matrix.shape}, device: {routing_matrix.device}")
            # Fallback: input matrix
            return F.softmax(routing_matrix, dim=-1)
    
    def _create_adjacency_mask(self, device=None):
        """8-neighbor adjacency over 3x3 grid."""
        mask = torch.zeros(9, 9, device=device)
        
        # 8-neighbor edges; clip to valid cell ids
        adjacency_pairs = [
            (0, 1), (0, 3), (0, 4), (1, 0), (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 1), (2, 4), (2, 5), (3, 0), (3, 1), (3, 4), (3, 6), (3, 7),
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 5), (4, 6), (4, 7), (4, 8),
            (5, 1), (5, 2), (5, 4), (5, 7), (5, 8), (6, 3), (6, 4), (6, 7),
            (7, 3), (7, 4), (7, 5), (7, 6), (7, 8), (8, 4), (8, 5), (8, 7)
        ]
        
        # Bounds-safe mask fill
        for i, j in adjacency_pairs:
            if 0 <= i < 9 and 0 <= j < 9:
                mask[i, j] = 1.0
        
        # Avoid div by zero
        row_sums = mask.sum(dim=1, keepdim=True)
        row_sums = torch.where(row_sums == 0, torch.ones_like(row_sums), row_sums)
        
        return mask.unsqueeze(0) / row_sums.unsqueeze(0)
    
    def _create_row_preference_mask(self, device=None):
        """Encourage within-row mixing."""
        mask = torch.zeros(9, 9, device=device)
        
        # Higher weight within each row
        for row in range(3):
            start_idx = row * 3
            for i in range(3):
                for j in range(3):
                    if i != j:
                        mask[start_idx + i, start_idx + j] = 0.5
        
        # Avoid div by zero
        row_sums = mask.sum(dim=1, keepdim=True)
        row_sums = torch.where(row_sums == 0, torch.ones_like(row_sums), row_sums)
        
        return mask.unsqueeze(0) / row_sums.unsqueeze(0)


class MatrixNetworkWithSkipConnections(MatrixNetwork):
    """
    MatrixNetwork with extra skip scaling.
    """
    def __init__(self, in_channels, num_blocks=4, dropout_rate=0.1, 
                 expansion_ratio=1.0, routing_type='spatial'):
        super().__init__(in_channels, num_blocks, dropout_rate, 
                        expansion_ratio, routing_type)
        
        # Skip scale
        self.skip_weights = nn.Parameter(torch.ones(9))
        
    def forward(self, x, domain_id=None):
        """
        Forward with skip connection
        """
        # Base matrix output
        output, routing_matrix = super().forward(x, domain_id)
        
        # Add skip
        skip_connection = x * self.skip_weights.sum()
        output = output + skip_connection
        
        return output, routing_matrix


class AdaptiveMatrixNetwork(MatrixNetwork):
    """
    MatrixNetwork with learned routing adjustment.
    """
    def __init__(self, in_channels, num_blocks=4, dropout_rate=0.1, 
                 expansion_ratio=1.0, routing_type='spatial'):
        super().__init__(in_channels, num_blocks, dropout_rate, 
                        expansion_ratio, routing_type)
        
        # Learned routing residual
        self.adaptive_adjuster = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 9, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, domain_id=None):
        """
        Forward with adaptive routing tweak
        """
        # Base routing
        base_output, base_routing = super().forward(x, domain_id)
        
        # Adjustment weights from x
        adaptive_weights = self.adaptive_adjuster(x).squeeze(-1).squeeze(-1)  # [B, 9]
        
        # Apply adjustment
        adjusted_routing = base_routing * adaptive_weights.unsqueeze(-1)
        adjusted_routing = F.softmax(adjusted_routing, dim=-1)
        
        return base_output, adjusted_routing  

class DomainFeatureExtractor(nn.Module):
    """
    Three-level CNN for domain cues; rows align with 3x3 matrix rows.
    """
    def __init__(self, in_channels=3, base_channels=32, dropout_rate=0.1):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.dropout_rate = dropout_rate
        
        # Conv1 -> high-res branch (matrix row 0)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )
        
        # Conv2 -> mid-res branch
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )
        
        # Conv3 -> low-res branch
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate)
        )
        
        # Per-level 1x1 adapters to common dim
        self.feature_adapters = nn.ModuleDict({
            'high_res': nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(base_channels, 128, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 64, kernel_size=1),
                nn.ReLU(inplace=True)
            ),
            'mid_res': nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(base_channels * 2, 128, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 64, kernel_size=1),
                nn.ReLU(inplace=True)
            ),
            'low_res': nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(base_channels * 4, 128, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 64, kernel_size=1),
                nn.ReLU(inplace=True)
            )
        })
        
        # Fuse three levels
        self.domain_fusion = nn.Sequential(
            nn.Linear(64 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True)
        )
        
        # Init conv weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Kaiming init for conv layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Args:
            x: image [B, C, H, W]
        Returns:
            dict of multi-scale features and fused vector
        """
        # High-res path
        high_res_feat = self.conv1(x)  # [B, base_channels, H, W]
        
        # Mid-res path
        mid_res_feat = self.conv2(high_res_feat)  # [B, base_channels*2, H/2, W/2]
        
        # Low-res path
        low_res_feat = self.conv3(mid_res_feat)  # [B, base_channels*4, H/4, W/4]
        
        # Adapt to 64-d
        high_res_adapted = self.feature_adapters['high_res'](high_res_feat).squeeze(-1).squeeze(-1)  # [B, 64]
        mid_res_adapted = self.feature_adapters['mid_res'](mid_res_feat).squeeze(-1).squeeze(-1)    # [B, 64]
        low_res_adapted = self.feature_adapters['low_res'](low_res_feat).squeeze(-1).squeeze(-1)    # [B, 64]
        
        # Fuse + nonlinear
        combined_features = torch.cat([high_res_adapted, mid_res_adapted, low_res_adapted], dim=1)  # [B, 192]
        fused_domain_features = self.domain_fusion(combined_features)  # [B, 64]
        
        return {
            'high_res_features': high_res_feat,      # row-0 scale
            'mid_res_features': mid_res_feat,        # row-1 scale
            'low_res_features': low_res_feat,        # row-2 scale
            'high_res_adapted': high_res_adapted,    # adapted high
            'mid_res_adapted': mid_res_adapted,      # adapted mid
            'low_res_adapted': low_res_adapted,      # adapted low
            'fused_domain_features': fused_domain_features  # fused
        }
    
    def get_feature_shapes(self, input_shape):
        """
        Debug helper: tensor shapes after each stage.
        """
        B, C, H, W = input_shape
        
        high_res_shape = (B, self.base_channels, H, W)
        mid_res_shape = (B, self.base_channels * 2, H // 2, W // 2)
        low_res_shape = (B, self.base_channels * 4, H // 4, W // 4)
        
        return {
            'high_res_features': high_res_shape,
            'mid_res_features': mid_res_shape,
            'low_res_features': low_res_shape,
            'high_res_adapted': (B, 64),
            'mid_res_adapted': (B, 64),
            'low_res_adapted': (B, 64),
            'fused_domain_features': (B, 64)
        }


class DomainFeatureExtractorWithAttention(DomainFeatureExtractor):
    """
    Three-level CNN + channel/spatial attention + Gram outputs.
    """
    def __init__(self, in_channels=3, base_channels=32, dropout_rate=0.1):
        super().__init__(in_channels, base_channels, dropout_rate)
        
        # Channel attention
        self.channel_attention = nn.ModuleDict({
            'high_res': self._build_channel_attention(base_channels),
            'mid_res': self._build_channel_attention(base_channels * 2),
            'low_res': self._build_channel_attention(base_channels * 4)
        })
        
        # Spatial attention
        self.spatial_attention = nn.ModuleDict({
            'high_res': self._build_spatial_attention(),
            'mid_res': self._build_spatial_attention(),
            'low_res': self._build_spatial_attention()
        })
    
    def _build_channel_attention(self, channels):
        """SE-style channel gate."""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(4, channels // 8), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(4, channels // 8), channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def _build_spatial_attention(self):
        """7x7 conv spatial gate."""
        return nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
    
    def _compute_gram_matrix(self, features):
        """
        Args:
            features: [B, C, H, W]
        Returns:
            gram_matrix: [B, C, C]
        """
        B, C, H, W = features.size()
        # [B, C, H*W]
        features_flat = features.view(B, C, H * W)
        # G = F F^T
        gram_matrix = torch.bmm(features_flat, features_flat.transpose(1, 2))
        # Normalize
        gram_matrix = gram_matrix / (H * W)
        return gram_matrix
    
    def forward(self, x):
        """
        Forward with attention; returns Gram dict
        """
        # Backbone convs
        high_res_feat = self.conv1(x)
        mid_res_feat = self.conv2(high_res_feat)
        low_res_feat = self.conv3(mid_res_feat)
        
        # Gram on raw features
        high_res_gram = self._compute_gram_matrix(high_res_feat)
        mid_res_gram = self._compute_gram_matrix(mid_res_feat)
        low_res_gram = self._compute_gram_matrix(low_res_feat)
        
        # Channel gate
        high_res_channel_att = self.channel_attention['high_res'](high_res_feat)
        mid_res_channel_att = self.channel_attention['mid_res'](mid_res_feat)
        low_res_channel_att = self.channel_attention['low_res'](low_res_feat)
        
        high_res_feat = high_res_feat * high_res_channel_att
        mid_res_feat = mid_res_feat * mid_res_channel_att
        low_res_feat = low_res_feat * low_res_channel_att
        
        # Spatial gate
        high_res_spatial_att = self.spatial_attention['high_res'](torch.mean(high_res_feat, dim=1, keepdim=True))
        mid_res_spatial_att = self.spatial_attention['mid_res'](torch.mean(mid_res_feat, dim=1, keepdim=True))
        low_res_spatial_att = self.spatial_attention['low_res'](torch.mean(low_res_feat, dim=1, keepdim=True))
        
        high_res_feat = high_res_feat * high_res_spatial_att
        mid_res_feat = mid_res_feat * mid_res_spatial_att
        low_res_feat = low_res_feat * low_res_spatial_att
        
        # Adapt to 64-d
        high_res_adapted = self.feature_adapters['high_res'](high_res_feat).squeeze(-1).squeeze(-1)
        mid_res_adapted = self.feature_adapters['mid_res'](mid_res_feat).squeeze(-1).squeeze(-1)
        low_res_adapted = self.feature_adapters['low_res'](low_res_feat).squeeze(-1).squeeze(-1)
        
        # Fuse + nonlinear
        combined_features = torch.cat([high_res_adapted, mid_res_adapted, low_res_adapted], dim=1)
        fused_domain_features = self.domain_fusion(combined_features)
        
        return {
            'high_res_features': high_res_feat,
            'mid_res_features': mid_res_feat,
            'low_res_features': low_res_feat,
            'high_res_adapted': high_res_adapted,
            'mid_res_adapted': mid_res_adapted,
            'low_res_adapted': low_res_adapted,
            'fused_domain_features': fused_domain_features,
            'gram_matrices': {
                'high_res_gram': high_res_gram,
                'mid_res_gram': mid_res_gram,
                'low_res_gram': low_res_gram
            },
            'attention_weights': {
                'high_res_channel': high_res_channel_att,
                'mid_res_channel': mid_res_channel_att,
                'low_res_channel': low_res_channel_att,
                'high_res_spatial': high_res_spatial_att,
                'mid_res_spatial': mid_res_spatial_att,
                'low_res_spatial': low_res_spatial_att
            }
        } 

class DomainFeatureBasedRouter(nn.Module):
    """
    Router from DomainFeatureExtractorWithAttention (multi-scale + Gram).
    """
    def __init__(self, feature_dim=64, num_blocks=9, num_domains=6):
        super().__init__()
        
        self.feature_dim = feature_dim  # per-level dim
        self.num_blocks = num_blocks    # 9 cells
        self.num_domains = num_domains
        
        # Domain embedding
        self.domain_embedding = nn.Embedding(num_domains, 64)
        
        # Three level MLPs
        self.high_res_processor = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU()
        )
        
        self.mid_res_processor = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU()
        )
        
        self.low_res_processor = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU()
        )
        
        # Gram MLPs per scale
        self.gram_processors = nn.ModuleDict({
            'high_res': self._build_gram_processor(32),  # base_channels
            'mid_res': self._build_gram_processor(64),   # base_channels * 2
            'low_res': self._build_gram_processor(128)   # base_channels * 4
        })
        
        # Cross-level interaction
        self.cross_level_interaction = nn.Sequential(
            nn.Linear(64 * 3, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU()
        )
        
        # Domain-conditional fusion
        self.domain_fusion = nn.Sequential(
            nn.Linear(128 + 64, 256),  # feats + domain emb
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU()
        )
        
        # Row-wise routers (3 logits each)
        self.high_res_routing = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3),  # row 0 -> 3 cells
            nn.Softmax(dim=-1)
        )
        
        self.mid_res_routing = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3),  # row 1
            nn.Softmax(dim=-1)
        )
        
        self.low_res_routing = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 3),  # row 2
            nn.Softmax(dim=-1)
        )
        
        # Global 9x9 logits
        self.global_coordinator = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_blocks * num_blocks),
            nn.Softmax(dim=-1)
        )
        
        # RoutingConstraints wrapper
        self.routing_constraints = RoutingConstraints()
        
        # Cache for debug / viz
        self.last_features = None
        self.last_routing_matrix = None
    
    def _build_gram_processor(self, gram_size):
        """
        MLP trunk for a flattened Gram of size gram_size**2.
        """
        return nn.Sequential(
            nn.Linear(gram_size * gram_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU()
        )
    
    def forward(self, domain_features, domain_id=None):
        """
        Build [B,9,9] routing from domain_features dict.
        Keys may include high/mid/low _adapted and optional gram_matrices.
        domain_id: [B] domain indices.
        """
        try:
            batch_size = domain_features['high_res_adapted'].size(0)
            device = domain_features['high_res_adapted'].device
            
            # Normalize domain_id dtype/shape/device
            if domain_id is None:
                domain_id = torch.zeros(batch_size, dtype=torch.long, device=device)
            else:
                # Move to x.device
                domain_id = domain_id.to(device)
                # Flatten to [B]
                if domain_id.dim() == 0:
                    domain_id = domain_id.view(1).expand(batch_size)
                elif domain_id.dim() == 2 and domain_id.size(1) == 1:
                    domain_id = domain_id.squeeze(1)
                # Round floats to long ids
                if torch.is_floating_point(domain_id):
                    domain_id = torch.round(domain_id).long()
                elif domain_id.dtype != torch.long:
                    domain_id = domain_id.long()
                # Clamp to valid domain ids
                domain_id = domain_id.clamp(min=0, max=self.num_domains - 1)
            
            # Pull adapted level feats
            high_res_feat = domain_features['high_res_adapted']  # [B, 64]
            mid_res_feat = domain_features['mid_res_adapted']    # [B, 64]
            low_res_feat = domain_features['low_res_adapted']    # [B, 64]
            
            # Level MLPs
            high_res_processed = self.high_res_processor(high_res_feat)  # [B, 64]
            mid_res_processed = self.mid_res_processor(mid_res_feat)     # [B, 64]
            low_res_processed = self.low_res_processor(low_res_feat)     # [B, 64]
            
            # Optional Gram path
            gram_features = []
            if 'gram_matrices' in domain_features:
                gram_matrices = domain_features['gram_matrices']
                
                # High-res Gram MLP
                if 'high_res_gram' in gram_matrices:
                    high_res_gram = gram_matrices['high_res_gram']  # [B, 32, 32]
                    high_res_gram_flat = high_res_gram.view(batch_size, -1)  # [B, 1024]
                    high_res_gram_processed = self.gram_processors['high_res'](high_res_gram_flat)  # [B, 64]
                    gram_features.append(high_res_gram_processed)
                
                # Mid-res Gram MLP
                if 'mid_res_gram' in gram_matrices:
                    mid_res_gram = gram_matrices['mid_res_gram']  # [B, 64, 64]
                    mid_res_gram_flat = mid_res_gram.view(batch_size, -1)  # [B, 4096]
                    mid_res_gram_processed = self.gram_processors['mid_res'](mid_res_gram_flat)  # [B, 64]
                    gram_features.append(mid_res_gram_processed)
                
                # Low-res Gram MLP
                if 'low_res_gram' in gram_matrices:
                    low_res_gram = gram_matrices['low_res_gram']  # [B, 128, 128]
                    low_res_gram_flat = low_res_gram.view(batch_size, -1)  # [B, 16384]
                    low_res_gram_processed = self.gram_processors['low_res'](low_res_gram_flat)  # [B, 64]
                    gram_features.append(low_res_gram_processed)
            
            # Concat Gram feats
            if gram_features:
                gram_combined = torch.cat(gram_features, dim=1)  # variable width
                # Add Gram path to level feats
                high_res_processed = high_res_processed + gram_features[0] if len(gram_features) > 0 else high_res_processed
                mid_res_processed = mid_res_processed + gram_features[1] if len(gram_features) > 1 else mid_res_processed
                low_res_processed = low_res_processed + gram_features[2] if len(gram_features) > 2 else low_res_processed
            
            # Cross-level mix
            combined_level_features = torch.cat([
                high_res_processed, mid_res_processed, low_res_processed
            ], dim=1)  # [B, 192]
            
            cross_level_features = self.cross_level_interaction(combined_level_features)  # [B, 128]
            
            # Domain embedding
            domain_emb = self.domain_embedding(domain_id)  # [B, 64]
            
            # Domain-conditional fusion
            domain_aware_features = self.domain_fusion(
                torch.cat([cross_level_features, domain_emb], dim=1)
            )  # [B, 128]
            
            # Row softmax logits
            high_res_routing = self.high_res_routing(domain_aware_features)  # [B, 3]
            mid_res_routing = self.mid_res_routing(domain_aware_features)    # [B, 3]
            low_res_routing = self.low_res_routing(domain_aware_features)    # [B, 3]
            
            # Fill first 3 columns per row from row routers
            routing_matrix = torch.zeros(batch_size, self.num_blocks, self.num_blocks, device=device)
            
            # Row 0 weights
            routing_matrix[:, 0, :3] = high_res_routing  # [B, 3] -> [B, 3]
            
            # Row 1 weights
            routing_matrix[:, 1, :3] = mid_res_routing   # [B, 3] -> [B, 3]
            
            # Row 2 weights
            routing_matrix[:, 2, :3] = low_res_routing   # [B, 3] -> [B, 3]
            
            # Broadcast global logits
            for i in range(3, 9):
                routing_matrix[:, i, :3] = high_res_routing * 0.4 + mid_res_routing * 0.3 + low_res_routing * 0.3
            
            # Remaining columns
            for j in range(3, 9):
                routing_matrix[:, :, j] = routing_matrix[:, :, 0] * 0.5 + routing_matrix[:, :, 1] * 0.3 + routing_matrix[:, :, 2] * 0.2
            
            # Global refine
            global_routing = self.global_coordinator(domain_aware_features)  # [B, 81]
            global_matrix = global_routing.view(batch_size, self.num_blocks, self.num_blocks)
            
            # Blend local + global
            routing_matrix = 0.7 * routing_matrix + 0.3 * global_matrix
            
            # RoutingConstraints
            routing_matrix = self.routing_constraints(routing_matrix)
            
            # Debug tensors
            self.last_features = {
                'high_res_processed': high_res_processed,
                'mid_res_processed': mid_res_processed,
                'low_res_processed': low_res_processed,
                'cross_level_features': cross_level_features,
                'domain_aware_features': domain_aware_features
            }
            self.last_routing_matrix = routing_matrix
            
            return routing_matrix
            
        except Exception as e:
            print(f"DomainFeatureBasedRouter forward failed: {e}")
            print(f"domain_features keys: {domain_features.keys()}")
            print(f"domain_id: {domain_id}")
            # Fallback: uniform routing
            batch_size = domain_features['high_res_adapted'].size(0)
            device = domain_features['high_res_adapted'].device
            default_matrix = torch.eye(9, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            return default_matrix 

# LT_Block adapter imports
from .LT_Block import LiteTransformerBlockV2, create_lite_transformer_block


class LTBlockAdapter(nn.Module):
    """
    NCHW <-> sequence adapter for LT_Block (same C in/out).
    """
    def __init__(self, in_channels, num_heads=8, mlp_ratio=4.0, 
                 drop_path=0.1, block_type='v2'):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        
        # Build LT block
        self.lt_block = create_lite_transformer_block(
            block_type=block_type,
            dim=in_channels,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_path=drop_path
        )
        
        # Same C: no extra proj
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            same shape
        """
        B, C, H, W = x.shape
        
        # NCHW -> [B,HW,C]
        x_seq = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        
        # LT forward
        if hasattr(self.lt_block, 'forward') and 'H' in self.lt_block.forward.__code__.co_varnames:
            # Blocks that need explicit H,W
            output_seq = self.lt_block(x_seq, H, W)
        else:
            # Global-attn variant
            output_seq = self.lt_block(x_seq)
        
        # [B,HW,C] -> NCHW
        output = output_seq.transpose(1, 2).view(B, C, H, W)
        
        return output


class LTBlock3x3Network(nn.Module):
    """
    3x3 grid of LT_Block modules; each row is one resolution band.
    """
    def __init__(self, in_channels, num_heads=8, mlp_ratio=4.0, 
                 drop_path=0.1, block_type='v2'):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        
        # 9 LT cells
        self.lt_blocks = nn.ModuleDict()
        for row in range(3):
            for col in range(3):
                block_name = f"lt_block_{row}_{col}"
                self.lt_blocks[block_name] = LTBlockAdapter(
                    in_channels=in_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path,
                    block_type=block_type
                )
        
        # Fusion: 9C concat or 3C row-sum modes
        self.feature_fusion_9 = nn.Sequential(
            nn.Conv2d(in_channels * 9, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        self.feature_fusion_3 = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        
        # Output head
        self.output_adapter = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, row_weights: None = None, routing_matrix: None = None):
        """
        Args:
            x: [B, C, H, W]
            row_weights: optional [B,3] or [B,3,3] per-row mix
            routing_matrix: optional [B,9,9]; first 3 cols per row used as weights
        Returns:
            [B, C, H, W]
        """
        # Seed cells with x
        block_features = {}
        for row in range(3):
            for col in range(3):
                block_name = f"lt_block_{row}_{col}"
                block_features[block_name] = x.clone()
        
        # Parallel LT cells
        # Simple parallel cell forward
        processed_features = {}
        for row in range(3):
            for col in range(3):
                block_name = f"lt_block_{row}_{col}"
                # Independent LT per cell
                processed_features[block_name] = self.lt_blocks[block_name](block_features[block_name])
        
        # Optional row softmax mix vs full concat
        if (row_weights is not None) or (routing_matrix is not None):
            B = x.size(0)
            row_fused = []
            # Row weights from routing_matrix[:, r*3:r*3+3]
            if (row_weights is None) and (routing_matrix is not None):
                # Build [B,3,3]
                rw = []
                for r in range(3):
                    start = r * 3
                    w = routing_matrix[:, r, start:start+3]
                    rw.append(w)
                row_weights = torch.stack(rw, dim=1)  # [B,3,3]
            # Broadcast [B,3] to [B,3,3]
            if row_weights.dim() == 2:
                row_weights = row_weights.unsqueeze(-1).repeat(1, 1, 3)
            # Softmax within each row
            row_weights = torch.softmax(row_weights, dim=-1)
            for r in range(3):
                y_sum = 0
                for c in range(3):
                    w_rc = row_weights[:, r, c].view(B, 1, 1, 1)
                    y_rc = processed_features[f"lt_block_{r}_{c}"]
                    y_sum = y_sum + w_rc * y_rc
                row_fused.append(y_sum)
            # Concat row sums -> 3C
            concatenated_features = torch.cat(row_fused, dim=1)
        else:
            # Concat 9 outputs -> 9C
            all_features = []
            for row in range(3):
                for col in range(3):
                    block_name = f"lt_block_{row}_{col}"
                    all_features.append(processed_features[block_name])
            concatenated_features = torch.cat(all_features, dim=1)  # [B, C*9, H, W]
        
        # Pick fusion by in_ch
        if concatenated_features.size(1) == self.in_channels * 9:
            fused_features = self.feature_fusion_9(concatenated_features)
        elif concatenated_features.size(1) == self.in_channels * 3:
            fused_features = self.feature_fusion_3(concatenated_features)
        else:
            raise RuntimeError(f"LTBlock3x3Network: unexpected concat channels {concatenated_features.size(1)}; expected {self.in_channels*9} or {self.in_channels*3}.")
        
        # Output conv
        output = self.output_adapter(fused_features)
        
        return output
    
    def get_complexity_info(self):
        """Rough FLOP estimate."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # FLOPs (very rough)
        input_size = 32  # nominal spatial size
        flops = 0
        
        # LT blocks (crude)
        lt_block_flops = self.in_channels * self.in_channels * input_size * input_size * 4  # attn+MLP
        flops += lt_block_flops * 9  # nine cells
        
        # Fusion + output head
        flops += self.in_channels * 9 * self.in_channels * input_size * input_size  # 1x1 conv
        flops += self.in_channels * self.in_channels * 9 * input_size * input_size  # 3x3 conv
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'estimated_flops': flops,
            'model_size_mb': total_params * 4 / (1024 * 1024)
        }
    
    def __repr__(self):
        return (f"LTBlock3x3Network(in={self.in_channels}, "
                f"num_heads={self.num_heads}, mlp_ratio={self.mlp_ratio})") 