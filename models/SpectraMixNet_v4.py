import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def _get_gn_groups(channels):
    """辅助函数：为GroupNorm选择合适的num_groups"""
    if channels >= 32:
        candidates = [32, 16, 8, 4, 2, 1]
    elif channels >= 16:
        candidates = [16, 8, 4, 2, 1]
    elif channels >= 8:
        candidates = [8, 4, 2, 1]
    elif channels >= 4:
        candidates = [4, 2, 1]
    else:
        candidates = [1]
    for num_groups in candidates:
        if channels % num_groups == 0:
            return num_groups
    return 1


# ------------------ 步骤1：区域自适应多尺度动态低通滤波组 ------------------
class HighLowFrequencyProcessingBlock(nn.Module):
    def __init__(self, dim):
        super(HighLowFrequencyProcessingBlock, self).__init__()
        self.dim = dim

        # === 区域自适应滤波器生成器 ===
        # 下采样到 H/4 × W/4，每个4×4区域生成一组滤波器权重
        self.filter_encoder = nn.Sequential(
            # stride=2 下采样 1
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1,
                      groups=dim, padding_mode='reflect'),
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GELU(),
            # stride=2 下采样 2
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1,
                      groups=dim, padding_mode='reflect'),
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GELU(),
        )

        # 3×3 保留动态滤波器权重生成器
        self.filter_gen_3 = nn.Conv2d(dim, dim * 9, kernel_size=1)
        
        # 5×5 和 7×7 改为静态可学习分组卷积核（Phase 1 轻量化）
        self.static_conv_5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2,
                                       groups=dim, bias=False, padding_mode='reflect')
        self.static_conv_7 = nn.Conv2d(dim, dim, kernel_size=7, padding=3,
                                       groups=dim, bias=False, padding_mode='reflect')

        # 三路低通结果的空间自适应融合门控
        dim3_g = _get_gn_groups(dim * 3)
        self.scale_fusion = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1),
            nn.GroupNorm(num_groups=dim3_g, num_channels=dim),
            nn.GELU(),
            nn.Conv2d(dim, 3, kernel_size=1),  # 3个尺度的空间门控
        )

        # === 低频处理分支（保留原结构，不改） ===
        self.low_freq_branch = nn.Sequential(
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.PReLU(),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=3, dilation=5, padding=5, groups=dim // 4),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=1),
            nn.PReLU(),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=3, padding=1, groups=dim // 4),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=1),
            nn.PReLU(),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=3, dilation=3, padding=3, groups=dim // 4),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=1),
            nn.PReLU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1)
        )

        # === 高频处理分支增强（v3: 1×1→dw3×3→1×1→dw3×3→1×1） ===
        self.high_freq_branch = nn.Sequential(
            nn.GroupNorm(num_groups=_get_gn_groups(dim), num_channels=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, padding_mode='reflect'),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, padding_mode='reflect'),
            nn.Conv2d(dim, dim, 1),
        )
        # 初始化最后一个 1×1 为 0，训练初期近似恒等映射
        nn.init.zeros_(self.high_freq_branch[-1].weight)
        nn.init.zeros_(self.high_freq_branch[-1].bias) if self.high_freq_branch[-1].bias is not None else None

        # === 频域融合模块（保留原结构，不改） ===
        dim2_g = _get_gn_groups(dim * 2)
        self.freq_fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, kernel_size=1),
            nn.GroupNorm(num_groups=dim2_g, num_channels=dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, kernel_size=1)
        )

    def _dynamic_lowpass(self, x, kernel_size, filter_gen):
        """
        单个尺度的区域自适应动态低通滤波
        x: (N, C, H, W)
        return low: (N, C, H, W)
        """
        n, c, h, w = x.shape
        k2 = kernel_size * kernel_size

        # 1. 生成区域自适应滤波器权重 (N, C*k2, H/4, W/4)
        x_down = self.filter_encoder(x)
        weights = filter_gen(x_down)

        # 2. 上采样到原分辨率并reshape
        weights = F.interpolate(weights, size=(h, w), mode='bilinear', align_corners=False)
        weights = weights.reshape(n, c, k2, h, w)
        weights = F.softmax(weights, dim=2)  # 对每个位置的k²权重归一化

        # 3. unfold提取局部patch
        pad = kernel_size // 2
        x_padded = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        x_unfold = F.unfold(x_padded, kernel_size=kernel_size, stride=1, padding=0)
        x_unfold = x_unfold.reshape(n, c, k2, h, w)

        # 4. 加权求和得到低通结果
        low = (x_unfold * weights).sum(dim=2)  # (N, C, H, W)
        return low

    def forward(self, x):
        n, c, h, w = x.shape

        # === 1. 区域自适应多尺度低通滤波 ===
        # 3×3 保留动态，5×5/7×7 使用静态可学习核（Phase 1 轻量化）
        low_3 = self._dynamic_lowpass(x, 3, self.filter_gen_3)
        low_5 = self.static_conv_5(x)
        low_7 = self.static_conv_7(x)

        # 三路低通结果的空间自适应融合
        low_concat = torch.cat([low_3, low_5, low_7], dim=1)  # (N, 3C, H, W)
        gate = self.scale_fusion(low_concat)  # (N, 3, H, W)
        gate = F.softmax(gate, dim=1)

        low_freq = (low_3 * gate[:, 0:1] +
                    low_5 * gate[:, 1:2] +
                    low_7 * gate[:, 2:3])
        high_freq = x - low_freq

        # === 2. 低频分支处理 ===
        enhanced_low = self.low_freq_branch(low_freq)

        # === 3. 高频分支处理 ===
        enhanced_high = self.high_freq_branch(high_freq) + high_freq

        # === 4. 融合高低频 ===
        fused = torch.cat([enhanced_low, enhanced_high], dim=1)
        output = self.freq_fusion(fused)

        return output


# ------------------ 其他模块保持不变 ------------------
class ECALayer(nn.Module):
    def __init__(self, channels, k_size=None, gamma=2, b=1):
        super(ECALayer, self).__init__()
        if k_size is None:
            t = int(abs((math.log2(channels) + b) / gamma))
            k_size = t if t % 2 else t + 1
            if k_size < 3:
                k_size = 3
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=k_size,
                              padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return y


class CGAFusion(nn.Module):
    def __init__(self, dim, eca_k_size=None):
        super(CGAFusion, self).__init__()
        self.channel_attn = ECALayer(channels=dim * 2, k_size=eca_k_size)
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim * 2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, feats):
        x_concat = torch.cat(feats, dim=1)
        attn_c = self.channel_attn(x_concat)
        attn_s = self.spatial_attn(x_concat)
        x_attended = x_concat * attn_c * attn_s
        C_half = x_attended.shape[1] // 2
        f1, f2 = x_attended[:, :C_half], x_attended[:, C_half:]
        return f1 + f2


class MultiScaleSpectralBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()

        dim_groups = _get_gn_groups(dim)
        dim2_groups = _get_gn_groups(dim * 2)

        self.norm1 = nn.GroupNorm(num_groups=dim_groups, num_channels=dim)
        self.norm2 = nn.GroupNorm(num_groups=dim_groups, num_channels=dim)
        self.norm3 = nn.GroupNorm(num_groups=dim_groups, num_channels=dim)

        self.conv1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, padding_mode='reflect')

        # 使用融合后的高低频模块
        self.frequency_processor = HighLowFrequencyProcessingBlock(dim)

        self.enhance_conv_s = nn.Conv2d(dim, dim, kernel_size=3, padding=3, groups=dim, dilation=3,
                                        padding_mode='reflect')
        self.enhance_conv_m = nn.Conv2d(dim, dim, kernel_size=5, padding=6, groups=dim, dilation=3,
                                        padding_mode='reflect')
        self.enhance_conv_l = nn.Conv2d(dim, dim, kernel_size=7, padding=9, groups=dim, dilation=3,
                                        padding_mode='reflect')

        self.Wv = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=3 // 2, groups=dim, padding_mode='reflect')
        )
        self.Wg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid()
        )
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1, padding=0, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.pa = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1, padding=0, bias=True),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid()
        )

        dim5_groups = _get_gn_groups(dim * 5)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 5, dim * 2, 1),
            nn.GroupNorm(dim2_groups, dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1)
        )

        dim3_groups = _get_gn_groups(dim * 3)
        dim4_groups = _get_gn_groups(dim * 4)
        self.mlp2 = nn.Sequential(
            nn.Conv2d(dim * 3, dim * 4, 1),
            nn.GroupNorm(dim4_groups, dim * 4),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, 1)
        )

        self.domain_fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, kernel_size=1),
            nn.GroupNorm(dim2_groups, dim * 2),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, kernel_size=1)
        )

    def forward(self, x):
        identity1 = x
        x_processed = self.norm1(x)
        x_processed = self.conv1(x_processed)
        x_base_feat = self.conv2(x_processed)

        # 使用融合后的高低频模块
        freq_enhanced = self.frequency_processor(x_processed)

        x_enhanced_s = self.enhance_conv_s(x_base_feat) + x_base_feat
        x_enhanced_m = self.enhance_conv_m(x_base_feat) + x_base_feat
        x_enhanced_l = self.enhance_conv_l(x_base_feat) + x_base_feat

        x_multi_scale_fused = torch.cat([
            x_base_feat,
            x_enhanced_s,
            x_enhanced_m,
            x_enhanced_l,
            freq_enhanced
        ], dim=1)
        x_mlp1_out = self.mlp(x_multi_scale_fused)
        x_after_res1 = identity1 + x_mlp1_out

        identity2 = x_after_res1
        x_norm2 = self.norm2(x_after_res1)

        att_wv_wg = self.Wv(x_norm2) * self.Wg(x_norm2)
        att_ca_weights = self.ca(x_norm2)
        att_ca_out = att_ca_weights * x_norm2
        att_pa_weights = self.pa(x_norm2)
        att_pa_out = att_pa_weights * x_norm2

        x_att_cat = torch.cat([att_wv_wg, att_ca_out, att_pa_out], dim=1)
        x_mlp2_out = self.mlp2(x_att_cat)
        x_after_res2 = identity2 + x_mlp2_out

        identity3 = x_after_res2
        x_norm3 = self.norm3(x_after_res2)
        final_freq_feat = self.frequency_processor(x_norm3)
        domain_fused = torch.cat([x_norm3, final_freq_feat], dim=1)
        final_enhancement = self.domain_fusion(domain_fused)
        x_final = identity3 + final_enhancement

        return x_final


class BasicLayer(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.blocks = nn.ModuleList([MultiScaleSpectralBlock(dim=dim) for _ in range(depth)])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

class LightTransposedAttention(nn.Module):
    """
    通道维度自注意力 (Restormer MDTA 简化版)。
    参数量 ≈ 4*dim² (qkv+proj) + 9*3*dim (dw) ≈ 8*dim²。
    当 dim=96 时仅 ~74k，极轻量。
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3,
                                padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # reshape to (b, head, c//head, h*w)
        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.reshape(b, c, h, w)
        out = self.proj(out)
        return out


class LightTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, ffn_ratio=2):
        super().__init__()
        g = _get_gn_groups(dim)
        self.norm1 = nn.GroupNorm(g, dim)
        self.attn = LightTransposedAttention(dim, num_heads)
        self.norm2 = nn.GroupNorm(g, dim)
        hidden = int(dim * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, padding_mode='reflect'),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x




class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        if kernel_size is None:
            kernel_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=patch_size,
                              padding=(kernel_size - patch_size + 1) // 2, padding_mode='reflect')

    def forward(self, x):
        return self.proj(x)


class PatchUnEmbed(nn.Module):
    def __init__(self, patch_size=4, out_chans=3, embed_dim=96, kernel_size=None):
        super().__init__()
        if kernel_size is None:
            kernel_size = 1
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans * patch_size ** 2, kernel_size=kernel_size,
                      padding=kernel_size // 2, padding_mode='reflect'),
            nn.PixelShuffle(patch_size)
        )

    def forward(self, x):
        return self.proj(x)


class SpectraMixNet(nn.Module):
    def __init__(self, in_chans=3, out_chans=4,
                 embed_dims=[24, 48, 96, 48, 24],
                 depths=[1, 1, 2, 1, 1]):
        super(SpectraMixNet, self).__init__()
        self.patch_size = 4
        self.patch_embed = PatchEmbed(patch_size=1, in_chans=in_chans, embed_dim=embed_dims[0], kernel_size=3)
        self.layer1 = BasicLayer(dim=embed_dims[0], depth=depths[0])
        self.patch_merge1 = PatchEmbed(patch_size=2, in_chans=embed_dims[0], embed_dim=embed_dims[1], kernel_size=3)
        self.skip1 = nn.Conv2d(embed_dims[0], embed_dims[0], 1)
        self.layer2 = BasicLayer(dim=embed_dims[1], depth=depths[1])
        self.patch_merge2 = PatchEmbed(patch_size=2, in_chans=embed_dims[1], embed_dim=embed_dims[2], kernel_size=3)
        self.skip2 = nn.Conv2d(embed_dims[1], embed_dims[1], 1)
        self.layer3 = nn.Sequential(
            BasicLayer(dim=embed_dims[2], depth=1),
            LightTransformerBlock(dim=embed_dims[2], num_heads=4),
            BasicLayer(dim=embed_dims[2], depth=1),
        )
        self.patch_split1 = PatchUnEmbed(patch_size=2, out_chans=embed_dims[3], embed_dim=embed_dims[2])
        self.fusion1 = CGAFusion(embed_dims[3])
        self.layer4 = BasicLayer(dim=embed_dims[3], depth=depths[3])
        self.patch_split2 = PatchUnEmbed(patch_size=2, out_chans=embed_dims[4], embed_dim=embed_dims[3])
        self.fusion2 = CGAFusion(embed_dims[4])
        self.layer5 = BasicLayer(dim=embed_dims[4], depth=depths[4])
        self.patch_unembed = PatchUnEmbed(patch_size=1, out_chans=out_chans, embed_dim=embed_dims[4], kernel_size=3)

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        mod_pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if mod_pad_h != 0 or mod_pad_w != 0:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, x):
        x_embed = self.patch_embed(x)
        l1_out = self.layer1(x_embed)
        skip1_feat_processed = self.skip1(l1_out)
        l2_in = self.patch_merge1(l1_out)
        l2_out = self.layer2(l2_in)
        skip2_feat_processed = self.skip2(l2_out)
        l3_in = self.patch_merge2(l2_out)
        l3_out = self.layer3(l3_in)
        dec1_in = self.patch_split1(l3_out)
        fused1 = self.fusion1([dec1_in, skip2_feat_processed]) + dec1_in
        l4_out = self.layer4(fused1)
        dec2_in = self.patch_split2(l4_out)
        fused2 = self.fusion2([dec2_in, skip1_feat_processed]) + dec2_in
        l5_out = self.layer5(fused2)
        out = self.patch_unembed(l5_out)
        return out

    def forward(self, x):
        H_orig, W_orig = x.shape[2:]
        x_padded = self.check_image_size(x)
        feat = self.forward_features(x_padded)
        K, B = torch.split(feat, (1, 3), dim=1)
        dehazed_img = K * x_padded - B + x_padded
        return dehazed_img[:, :, :H_orig, :W_orig]


def SpectraMixNet_t():
    return SpectraMixNet(
        embed_dims=[24, 48, 96, 48, 24],
        depths=[1, 1, 2, 1, 1])
