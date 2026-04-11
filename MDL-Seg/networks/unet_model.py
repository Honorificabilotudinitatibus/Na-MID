""" Full assembly of the parts to form the complete network """

from .unet_part import *
from networks.SwinTransformer import SwinTransformerBlock
from networks.unet_part import ParallelFeatureExtractor
from networks.unet_part import SequentialFeatureBlocks
from networks.LT_Block import LiteTransformerBlockV2
from networks.LT_Block import LiteTransformerBlockEfficient
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x, feature = False):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        if feature:
            return logits, x
        else:
            return logits
        
class UNet_Select(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False, patch_size=256, k=True):
        super(UNet_Select, self).__init__()
        self.k = k
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.feat_size = (patch_size // 16, patch_size // 16)
        swin_dim = 1024 // factor

        self.window_size = 8
        if min(self.feat_size) < self.window_size:
            self.window_size = min(self.feat_size)

        self.shift_size = self.window_size // 2
        if self.shift_size > 0 and self.window_size % 2 != 0:
            self.shift_size = 0 

        self.swin_blocks1 = nn.Sequential(
            *[SwinTransformerBlock(
                dim=swin_dim,
                input_resolution=self.feat_size,
                num_heads=8,
                window_size=self.window_size,
                shift_size=self.shift_size if (i % 2 == 1) else 0,
                mlp_ratio=4.0,
                drop=0.1,
                attn_drop=0.1,
                drop_path=0.1
            ) for i in range(4)]  
        )

        self.swin_blocks2 = nn.Sequential(
            *[SwinTransformerBlock(
                dim=swin_dim,
                input_resolution=self.feat_size,
                num_heads=8,
                window_size=self.window_size,
                shift_size=self.shift_size if (i % 2 == 1) else 0,
                mlp_ratio=4.0,
                drop=0.1,
                attn_drop=0.1,
                drop_path=0.1
            ) for i in range(4)]  
        )
        upsample_mode = 'bilinear' 
        align_flag = True 

        self.up_from_x2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=align_flag),
            nn.Conv2d(256, 128, kernel_size=3, padding=1)
        )
        self.conv1_1 = DoubleConv(256, 128)  # x1 + up(x2_up)
        self.up_from_x1_1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=align_flag),
            nn.Conv2d(128, 64, kernel_size=3, padding=1)
        )
        self.conv0_1 = DoubleConv(128, 64)  # x0 + up(x1_1)
        self.conv1_2 = DoubleConv(128*3, 128)  # x1 + x1_1 + up(x2_up)
        self.up_from_x1_2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=align_flag),
            nn.Conv2d(128, 64, kernel_size=3, padding=1)
        )
        self.conv0_2 = DoubleConv(64*3, 64)  # x0 + x0_1 + up(x1_2)
        self.conv0_3 = DoubleConv(64*4, 64)  # x0 + x0_1 + x0_2 + up(x1_2)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up4(64, 64, bilinear)
        self.outc = OutConv(64, n_classes)
            
    def forward(self, x, feature=False):
        x0 = self.inc(x)    # [B,64,H,W]
        x1 = self.down1(x0) # [B,128,H/2,W/2]
        x2 = self.down2(x1) # [B,256,H/4,W/4]
        x3 = self.down3(x2) # [B,512,H/8,W/8]
        x4 = self.down4(x3) # [B,1024,H/16,W/16]

        if self.k:
            B, C, H, W = x4.shape
            x4_swin = x4.permute(0, 2, 3, 1).view(B, H * W, C)
            x4_swin = self.swin_blocks1(x4_swin)
            x4_swin = self.swin_blocks2(x4_swin)
            x4 = x4_swin.view(B, H, W, C).permute(0, 3, 1, 2)
        x3_up = self.up1(x4, x3)  # [B,512,H/8,W/8]
        x2_up = self.up2(x3_up, x2)  # [B,256,H/4,W/4]
        x2_up_sampled = self.up_from_x2(x2_up)  # [B,128,H/2,W/2]

        # print(f'x1 shape:{x1.shape}, x2_up_sampled shape:{x2_up_sampled.shape}')
        x1_1 = self.conv1_1(torch.cat([x1, x2_up_sampled], dim=1))  # [B,128,H/2,W/2]
        x1_1_up = self.up_from_x1_1(x1_1)  # [B,64,H,W]

        # print(f'x0 shape:{x0.shape}, x1_1 shape:{x1_1.shape}')
        x0_1 = self.conv0_1(torch.cat([x0, x1_1_up], dim=1))  # [B,64,H,W]

        # print(f"x1 shape:{x1.shape}, x1_1 shapeL{x1_1.shape}, x2_up_sampled shape:{x2_up_sampled.shape}")
        x1_2_input = torch.cat([x1, x1_1, x2_up_sampled], dim=1)
        x1_2 = self.conv1_2(x1_2_input)  # [B,128,H/2,W/2]
        x1_2_up = self.up_from_x1_2(x1_2)  # [B,64,H,W]

        # print(f"x0 shape:{x0.shape}, x0_1 shape:{x0_1.shape}, x1_2_up shape:{x1_2_up.shape}")
        x0_2_input = torch.cat([x0, x0_1, x1_2_up], dim=1)
        x0_2 = self.conv0_2(x0_2_input)  # [B,64,H,W]

        # print(f"x0 shape:{x0.shape}, x0_1 shape:{x0_1.shape}, x0_2 shape:{x0_2.shape}, x1_2_up shape:{x1_2_up.shape}")
        x0_3_input = torch.cat([x0, x0_1, x0_2, x1_2_up], dim=1)  # [B,64*4,H,W]
        x0_3 = self.conv0_3(x0_3_input)  # [B,64,H,W]
        x_out = self.up4(x0_3, x0)  # [B,64,H,W] -> [B,64,H,W]
        logits = self.outc(x_out)  # [B,n_classes,H,W]
        
        if feature:
            return logits, x_out
        return logits

class BinaryGateGumbel(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=128, tau=1.0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 4)  
        self.tau = tau  
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)  
        
        if not self.training:
            return (logits >= 0).float()
        else:
            noise = torch.rand_like(logits)
            gumbel_noise = -torch.log(-torch.log(noise + 1e-10) + 1e-10)
            gumbel_logits = (logits + gumbel_noise) / self.tau
            binary_mask = torch.sigmoid(gumbel_logits)  
            return binary_mask



class UNet_AT(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet_AT, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)  
        
        self.down3_orig = Down(256, 512)     
        self.down3_at = Down_AT(256, 512)   
        
        factor = 2 if bilinear else 1
        self.down4_orig = Down(512, 1024 // factor)  
        self.bottleneck_at = ATConv(512, 1024 // factor)
        
        self.up1_orig = Up(1024, 512 // factor, bilinear) 
        self.up1_at = Up_AT(1024, 512 // factor)  
        
        self.up2_orig = Up(512, 256 // factor, bilinear)  
        self.up2_at = Up_AT(512, 256 // factor)    
        
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)
    
    def forward(self, x, feature=False, control_vector=[1, 1, 1, 1]):
        x1 = self.inc(x)   # [B,64,H,W]
        x2 = self.down1(x1) # [B,128,H/2,W/2]
        x3 = self.down2(x2) # [B,256,H/4,W/4]
        
        if control_vector[0]: 
            x4 = self.down3_at(x3) * control_vector[0]  # [B,512,H/8,W/8]
        else: 
            x4 = self.down3_orig(x3) * control_vector[0]  # [B,512,H/8,W/8]
        
        if control_vector[1]:  
            x5 = self.bottleneck_at(x4) * control_vector[1]  # [B,1024,H/16,W/16]
        else:  
            x5 = self.down4_orig(x4) * control_vector[1]  # [B,1024,H/16,W/16]
        
        if control_vector[2]: 
            x = self.up1_at(x5, x4) * control_vector[2]  # [B,512,H/8,W/8]
        else:  
            x = self.up1_orig(x5, x4) * control_vector[2]  # [B,512,H/8,W/8]
        
        if control_vector[3]: 
            x_up = self.up2_at(x, x3) * control_vector[3]  # [B,256,H/4,W/4]
        else: 
            x_up = self.up2_orig(x, x3) * control_vector[3]  # [B,256,H/4,W/4]
        
        x = self.up3(x_up, x2)  # [B,128,H/2,W/2]
        x = self.up4(x, x1)    # [B,64,H,W]
        
        logits = self.outc(x)
        
        if feature:
            return logits, x
        return logits

class UNet_EH(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet_EH, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.bottleneck = ParallelFeatureExtractor(
            in_channels=1024//factor,
            expansion=1,
            residual=True,
            dropout_rate=0.1
        )

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x, feature = False):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        bottleneck_features = self.bottleneck(x5)

        x = self.up1(bottleneck_features, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        if feature:
            return logits, {
                'bottleneck':bottleneck_features,
                'final': x
            }
        else:
            return logits
        
# TODO: refine routing; inspect low-frequency stats across domains
class UNetWithAOA(nn.Module):
    """
    UNet network with integrated attention orchestration Bottleneck
    Only add Bottleneck module on the basis of original UNet
    """
    def __init__(self, n_channels, n_classes, bilinear=False,
                 aoa_dilations=[1, 2, 4, 8], 
                 aoa_routing='global',
                 aoa_expansion=1.0,
                 aoa_blocks=1,
                 extract_features=False,
                 ):
        """
        Parameters:
        - Original UNet parameters
        - aoa_dilations: Expert dilation rate configuration
        - aoa_routing: Routing mechanism ('global' global or 'spatial' spatial)
        - aoa_expansion: Channel expansion ratio
        - aoa_blocks: Number of Bottleneck blocks
        - extract_features: Whether to extract Bottleneck features
        """
        super(UNetWithAOA, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.extract_features = extract_features

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        self.aoa_bottleneck = AttentionOrchestrationBottleneck(
            in_channels=1024 // factor,
            num_blocks=aoa_blocks,
            dilations=aoa_dilations,
            expansion_ratio=aoa_expansion,
            routing_type=aoa_routing
        )
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)
        
        print(f"UNetWithAOA initialization completed - Bottleneck type: {self.aoa_bottleneck}")

    def forward(self, x, feature=False):
        x1 = self.inc(x)       # [B, 64, H, W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        x5 = self.down4(x4)    # [B, 1024//factor, H/16, W/16]
        
        bottleneck_out = self.aoa_bottleneck(x5)
        
        x = self.up1(bottleneck_out, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        
        if feature:
            features = {
                "bottleneck": bottleneck_out,
                "decoder": x
            }
            return logits, features
        else:
            return logits
    
    def get_router_weights(self):
        """Get route weight"""
        return self.aoa_bottleneck.get_router_weights()
    
    def get_bottleneck_config(self):
        """Get Bottleneck configuration information"""
        return {
            "dilations": self.aoa_bottleneck.dilations,
            "routing_type": self.aoa_bottleneck.routing_type,
            "expansion_ratio": self.aoa_bottleneck.expansion_ratio,
            "num_blocks": self.aoa_bottleneck.num_blocks
        }

# UNet with MatrixNetwork inserted between down4 and up1 as bottleneck
class UNetWithMatrixBottleneck(nn.Module):
    """
    Inserts MatrixNetwork between UNet down4 and up1.
    Uses DomainFeatureExtractorWithAttention and DomainFeatureBasedRouter.
    """
    def __init__(self, n_channels, n_classes, bilinear=False,
                 matrix_blocks=4,
                 matrix_dropout=0.1,
                 matrix_expansion=1.0,
                 matrix_routing='spatial',
                 extract_features=False,
                 num_domains=6):
        """
        Args:
        - n_channels: input channels
        - n_classes: number of classes
        - bilinear: use bilinear upsampling in decoder
        - matrix_blocks: stacked bottlenecks inside MatrixNetwork
        - matrix_dropout: dropout rate
        - matrix_expansion: channel expansion ratio
        - matrix_routing: 'spatial' or 'global'
        - extract_features: return bottleneck-side tensors
        - num_domains: number of domains for routing
        """
        super(UNetWithMatrixBottleneck, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.extract_features = extract_features
        self.num_domains = num_domains

        # UNet encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # Domain feature extractor (non-augmented / raw images)
        self.domain_extractor = DomainFeatureExtractorWithAttention(
            in_channels=n_channels,
            base_channels=32,
            dropout_rate=matrix_dropout
        )

        # Domain-conditioned router
        self.domain_router = DomainFeatureBasedRouter(
            feature_dim=64,
            num_blocks=9,  # 3x3 grid of blocks
            num_domains=num_domains
        )

        # MatrixNetwork bottleneck
        self.matrix_bottleneck = MatrixNetwork(
            in_channels=1024 // factor,
            num_blocks=matrix_blocks,
            dropout_rate=matrix_dropout,
            expansion_ratio=matrix_expansion,
            routing_type=matrix_routing
        )

        # UNet decoder
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

        print(f"UNetWithMatrixBottleneck init done")
        print(f"- MatrixNetwork: blocks={matrix_blocks}, routing={matrix_routing}, expansion={matrix_expansion}")
        print(f"- Domain extractor: {self.domain_extractor}")
        print(f"- Domain router: {self.domain_router}")

    def forward(self, x, x_d=None, domain_id=None, feature=False):
        """
        Forward.
        Args:
            x: augmented input [B, C, H, W]
            x_d: raw image [B, C, H, W] for domain features
            domain_id: domain id [B]
            feature: return auxiliary feature dict
        """
        # 1) Domain features from raw image
        if x_d is not None:
            domain_features = self.domain_extractor(x_d)
        else:
            # Fallback: use augmented x if raw is missing
            domain_features = self.domain_extractor(x)
        
        # 2) Routing matrix
        routing_matrix = self.domain_router(domain_features, domain_id)
        
        # 3) Encoder
        x1 = self.inc(x)       # [B, 64, H, W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        x5 = self.down4(x4)    # [B, 1024//factor, H/16, W/16]

        # 4) MatrixNetwork bottleneck (routed)
        matrix_out, _ = self.matrix_bottleneck(x5, domain_id=domain_id, external_routing_matrix=routing_matrix)

        # 5) Decoder
        x = self.up1(matrix_out, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)

        if feature:
            features = {
                "bottleneck": matrix_out,
                "decoder": x,
                "routing_matrix": routing_matrix,
                "domain_features": domain_features
            }
            return logits, features
        else:
            return logits

    def get_routing_matrix(self):
        """Last routing matrix (for visualization)."""
        return self.domain_router.last_routing_matrix

    def get_domain_features(self, x_d):
        """Domain features from raw image."""
        return self.domain_extractor(x_d)

    def get_bottleneck_config(self):
        """MatrixNetwork config dict."""
        return {
            "num_blocks": self.matrix_bottleneck.num_blocks,
            "routing_type": self.matrix_bottleneck.routing_type,
            "expansion_ratio": self.matrix_bottleneck.expansion_ratio,
            "num_domains": self.num_domains
        }

class UNetWithLTBlock3x3Bottleneck(nn.Module):
    """
    UNet with LTBlock3x3Network between down4 and up1.
    Same domain extractor + router as matrix variant; lighter LT blocks.
    """
    def __init__(self, n_channels, n_classes, bilinear=False,
                 lt_num_heads=8,
                 lt_mlp_ratio=4.0,
                 lt_drop_path=0.1,
                 lt_block_type='v2',
                 extract_features=False,
                 num_domains=6):
        """
        Args:
        - n_channels, n_classes, bilinear: standard UNet
        - lt_num_heads, lt_mlp_ratio, lt_drop_path, lt_block_type: LT block hyperparams
        - extract_features: return bottleneck tensors
        - num_domains: routing domain count
        """
        super(UNetWithLTBlock3x3Bottleneck, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.extract_features = extract_features
        self.num_domains = num_domains

        # UNet encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # Domain feature extractor (non-augmented / raw images)
        self.domain_extractor = DomainFeatureExtractorWithAttention(
            in_channels=n_channels,
            base_channels=32,
            dropout_rate=0.1
        )

        # Domain-conditioned router
        self.domain_router = DomainFeatureBasedRouter(
            feature_dim=64,
            num_blocks=9,  # 3x3 grid of blocks
            num_domains=num_domains
        )

        # LTBlock3x3Network bottleneck
        self.lt_bottleneck = LTBlock3x3Network(
            in_channels=1024 // factor,
            num_heads=lt_num_heads,
            mlp_ratio=lt_mlp_ratio,
            drop_path=lt_drop_path,
            block_type=lt_block_type
        )

        # UNet decoder
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

        print(f"UNetWithLTBlock3x3Bottleneck init done")
        print(f"- LTBlock3x3Network: num_heads={lt_num_heads}, mlp_ratio={lt_mlp_ratio}, block_type={lt_block_type}")
        print(f"- Domain extractor: {self.domain_extractor}")
        print(f"- Domain router: {self.domain_router}")
        print(f"- Using LT_Block instead of EfficientMatrixNetwork (lighter)")

    def forward(self, x, x_d=None, domain_id=None, feature=False):
        """
        Forward.
        Args:
            x: augmented input [B, C, H, W]
            x_d: raw image [B, C, H, W] for domain features
            domain_id: domain id [B]
            feature: return auxiliary feature dict
        """
        # 1) Domain features from raw image
        if x_d is not None:
            domain_features = self.domain_extractor(x_d)
        else:
            # Fallback: use augmented x if raw is missing
            domain_features = self.domain_extractor(x)
        
        # 2) Routing matrix
        routing_matrix = self.domain_router(domain_features, domain_id)
        
        # 3) Encoder
        x1 = self.inc(x)       # [B, 64, H, W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        x5 = self.down4(x4)    # [B, 1024//factor, H/16, W/16]

        # 4) LTBlock3x3Network bottleneck (routed)
        lt_out = self.lt_bottleneck(x5, routing_matrix=routing_matrix)

        # 5) Decoder
        x = self.up1(lt_out, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)

        if feature:
            features = {
                "bottleneck": lt_out,
                "decoder": x,
                "routing_matrix": routing_matrix,
                "domain_features": domain_features
            }
            return logits, features
        else:
            return logits

    def get_routing_matrix(self):
        """Last routing matrix (for visualization)."""
        return self.domain_router.last_routing_matrix

    def get_domain_features(self, x_d):
        """Domain features from raw image."""
        return self.domain_extractor(x_d)

    def get_bottleneck_config(self):
        """LTBlock3x3Network config dict."""
        return {
            "num_heads": self.lt_bottleneck.num_heads,
            "mlp_ratio": self.lt_bottleneck.mlp_ratio,
            "num_domains": self.num_domains,
            "bottleneck_type": "LTBlock3x3Network"
        }
    
    def get_complexity_info(self):
        """Approximate complexity / param stats."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # Bottleneck complexity breakdown
        bottleneck_complexity = self.lt_bottleneck.get_complexity_info()
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),
            'bottleneck_params': bottleneck_complexity['total_params'],
            'bottleneck_flops': bottleneck_complexity['estimated_flops'],
            'bottleneck_type': 'LTBlock3x3Network'
        }


# === Style extractor + router (Gram-based bottleneck) ===

class LightweightCNN(nn.Module):
    """
    Lightweight depthwise-separable CNN with optional residual.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(LightweightCNN, self).__init__()
        
        # Depthwise separable conv
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        
        # BN + activation
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        
        # Residual if same C and stride 1
        self.use_residual = (in_channels == out_channels and stride == 1)
        
    def forward(self, x):
        residual = x
        
        # Depthwise separable conv
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)
        
        # Residual add
        if self.use_residual:
            out = out + residual
            
        out = self.activation(out)
        return out


class GramMatrixCalculator(nn.Module):
    """
    Gram matrix from feature maps (style).
    """
    def __init__(self):
        super(GramMatrixCalculator, self).__init__()
        
    def forward(self, features):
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
        gram_matrix = gram_matrix / (C * H * W)
        
        return gram_matrix


class StyleExtractor(nn.Module):
    """
    Alternating lightweight CNN + window LiteTransformerBlock (x3).
    Strided CNN reduces tokens; window attention saves memory.
    """
    def __init__(self, in_channels=3, feature_dims=[16, 32, 64]):
        super(StyleExtractor, self).__init__()
        
        self.feature_dims = feature_dims
        self.num_blocks = len(feature_dims)
        
        # Interleaved CNN + LT blocks
        self.blocks = nn.ModuleList()
        self.gram_calculators = nn.ModuleList()
        
        current_channels = in_channels
        
        for i, dim in enumerate(feature_dims):
            # CNN stage
            # Stride-2 to limit attention tokens
            cnn_block = LightweightCNN(current_channels, dim, stride=2)
            self.blocks.append(cnn_block)
            
            # Window attention (subquadratic in spatial size)
            lt_block = LiteTransformerBlockEfficient(
                dim=dim,
                num_heads=4,
                window_size=7,
                mlp_ratio=2.0,
                drop=0.1
            )
            self.blocks.append(lt_block)
            
            # Gram head
            gram_calc = GramMatrixCalculator()
            self.gram_calculators.append(gram_calc)
            
            current_channels = dim
    
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W]
        Returns:
            gram_matrices: list of [B, C, C]
            features: list of [B, C, H', W']
        """
        gram_matrices = []
        features = []
        
        # CNN / LT / Gram pipeline
        for i in range(0, len(self.blocks), 2):  # CNN + LT pair
            # CNN
            x = self.blocks[i](x)  # CNN
            features.append(x)
            
            # LT block
            B, C, H, W = x.shape
            x_flat = x.view(B, C, H * W).transpose(1, 2)  # [B, H*W, C]
            # Window attn needs H, W
            x_flat = self.blocks[i + 1](x_flat, H, W)
            x = x_flat.transpose(1, 2).view(B, C, H, W)  # back to NCHW
            
            # Gram
            gram_idx = i // 2
            # Pool before Gram to save memory
            x_pooled = F.adaptive_avg_pool2d(x, output_size=(32, 32))
            gram_matrix = self.gram_calculators[gram_idx](x_pooled)
            gram_matrices.append(gram_matrix)
        
        return gram_matrices, features


class RouterNetwork(nn.Module):
    """
    Maps multi-scale Gram matrices to bottleneck layer weights.
    """
    def __init__(self, gram_dims=[16, 32, 64], bottleneck_layers=4):
        super(RouterNetwork, self).__init__()
        
        self.gram_dims = gram_dims
        self.bottleneck_layers = bottleneck_layers
        self.num_gram_levels = len(gram_dims)
        
        # Per-level Gram MLP
        self.gram_processors = nn.ModuleList()
        for dim in gram_dims:
            processor = nn.Sequential(
                nn.Linear(dim * dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, bottleneck_layers)  # per-layer logits
            )
            self.gram_processors.append(processor)
        
        # Fuse level-wise logits
        self.fusion_net = nn.Sequential(
            nn.Linear(bottleneck_layers * self.num_gram_levels, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, bottleneck_layers)
        )
        
        # Softmax weights
        self.weight_activation = nn.Softmax(dim=-1)
        
    def forward(self, gram_matrices):
        """
        Args:
            gram_matrices: list of [B, C, C]
        Returns:
            bottleneck_weights: [B, bottleneck_layers]
        """
        B = gram_matrices[0].shape[0]
        level_weights = []
        
        # Each Gram level
        for i, gram_matrix in enumerate(gram_matrices):
            # Flatten Gram
            gram_flat = gram_matrix.view(B, -1)  # [B, C*C]
            
            # Level MLP
            level_weight = self.gram_processors[i](gram_flat)  # [B, bottleneck_layers]
            level_weights.append(level_weight)
        
        # Concat + fusion MLP
        fused_input = torch.cat(level_weights, dim=-1)  # [B, bottleneck_layers * num_levels]
        bottleneck_weights = self.fusion_net(fused_input)  # [B, bottleneck_layers]
        
        # Normalize weights
        bottleneck_weights = self.weight_activation(bottleneck_weights)
        
        return bottleneck_weights


class AdaptiveBottleneck(nn.Module):
    """
    Dilated conv stack weighted per layer by router output.
    """
    def __init__(self, in_channels, num_layers=4, base_dilations=[1, 2, 4, 8]):
        super(AdaptiveBottleneck, self).__init__()
        
        self.num_layers = num_layers
        self.base_dilations = base_dilations
        
        # Dilated conv blocks
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=base_dilations[i], dilation=base_dilations[i]),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels, 1),
                nn.BatchNorm2d(in_channels)
            )
            self.layers.append(layer)
        
        self.final_activation = nn.ReLU(inplace=True)
        
    def forward(self, x, weights):
        """
        Args:
            x: [B, C, H, W]
            weights: [B, num_layers]
        Returns:
            output: [B, C, H, W]
        """
        B, C, H, W = x.shape
        outputs = []
        
        # Stack layers
        for i, layer in enumerate(self.layers):
            layer_out = layer(x)
            # Scale by router weight
            weight = weights[:, i:i+1].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
            weighted_out = layer_out * weight
            outputs.append(weighted_out)
        
        # Residual add and fuse
        residual = x
        fused_output = sum(outputs) + residual
        output = self.final_activation(fused_output)
        
        return output


class UNetWithStyleRouter(nn.Module):
    """
    UNet with Gram-based style extractor and learned bottleneck weights.
    Expects raw_image (e.g. from FundusSegmentation_A_Raw) for style path.
    """
    def __init__(self, n_channels, n_classes, bilinear=False,
                 style_feature_dims=[16, 32, 64],
                 bottleneck_layers=4,
                 base_dilations=[1, 2, 4, 8]):
        super(UNetWithStyleRouter, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # UNet encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        # Style extractor on raw image
        self.style_extractor = StyleExtractor(
            in_channels=n_channels,
            feature_dims=style_feature_dims
        )
        
        # Router MLPs
        self.router_network = RouterNetwork(
            gram_dims=style_feature_dims,
            bottleneck_layers=bottleneck_layers
        )
        
        # Adaptive bottleneck
        self.adaptive_bottleneck = AdaptiveBottleneck(
            in_channels=1024 // factor,
            num_layers=bottleneck_layers,
            base_dilations=base_dilations
        )
        
        # UNet decoder
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)
        
        print(f"UNetWithStyleRouter init done")
        print(f"  Style extractor dims: {style_feature_dims}")
        print(f"  Bottleneck layers: {bottleneck_layers}")
        print(f"  Dilations: {base_dilations}")
    
    def forward(self, x, raw_image=None, feature=False):
        """
        Args:
            x: [B, C, H, W] (often augmented)
            raw_image: [B, C, H, W] for style path
            feature: return dict of intermediates
        Returns:
            logits: [B, n_classes, H, W]
            features: optional dict
        """
        # Default raw_image to x
        if raw_image is None:
            raw_image = x
        
        # UNet encoder
        x1 = self.inc(x)       # [B, 64, H, W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        x5 = self.down4(x4)    # [B, 1024//factor, H/16, W/16]
        
        # Style path
        gram_matrices, style_features = self.style_extractor(raw_image)
        
        # Router: Gram matrices -> bottleneck weights
        bottleneck_weights = self.router_network(gram_matrices)
        
        # Adaptive bottleneck forward
        bottleneck_out = self.adaptive_bottleneck(x5, bottleneck_weights)
        
        # UNet decoder
        x = self.up1(bottleneck_out, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        
        if feature:
            features = {
                "bottleneck": bottleneck_out,
                "decoder": x,
                "gram_matrices": gram_matrices,
                "style_features": style_features,
                "bottleneck_weights": bottleneck_weights
            }
            return logits, features
        else:
            return logits
    
    def get_style_info(self, raw_image):
        """
        Style diagnostics (Gram, features, weights).
        Args:
            raw_image: [B, C, H, W]
        """
        with torch.no_grad():
            gram_matrices, style_features = self.style_extractor(raw_image)
            bottleneck_weights = self.router_network(gram_matrices)
            
            return {
                "gram_matrices": gram_matrices,
                "style_features": style_features,
                "bottleneck_weights": bottleneck_weights
            }
    
    def get_model_info(self):
        """
        Parameter counts by submodule.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        style_params = sum(p.numel() for p in self.style_extractor.parameters())
        router_params = sum(p.numel() for p in self.router_network.parameters())
        bottleneck_params = sum(p.numel() for p in self.adaptive_bottleneck.parameters())
        
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "model_size_mb": total_params * 4 / (1024 * 1024),
            "style_extractor_params": style_params,
            "router_network_params": router_params,
            "adaptive_bottleneck_params": bottleneck_params,
            "style_feature_dims": self.style_extractor.feature_dims,
            "bottleneck_layers": self.adaptive_bottleneck.num_layers
        }

