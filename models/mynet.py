import torch
from torch import nn
import torch.nn.functional as F

def nlc_to_nchw(x):
    B, L, C = x.shape
    size = int(L**0.5)
    return x.transpose(1, 2).reshape(B, C, size, size)

def nchw_to_nlc(x):
    return x.flatten(2).transpose(1, 2).contiguous()

def drop_path_f(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path_f(x, self.drop_prob, self.training)

class MixFFN(nn.Module):
    def __init__(self,
                 embed_dim,
                 feedforward_channels,
                 act=None,
                 ffn_drop=0.,
                 dropout_layer=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.feedforward_channels = feedforward_channels
        self.activate = act()

        fc1 = nn.Conv2d(
            in_channels=embed_dim,
            out_channels=feedforward_channels,
            kernel_size=1,
            stride=1,
            bias=True)
        pe_conv = nn.Conv2d(
            in_channels=feedforward_channels,
            out_channels=feedforward_channels,
            kernel_size=3,
            stride=1,
            padding=(3 - 1) // 2,
            bias=True,
            groups=feedforward_channels)
        fc2 = nn.Conv2d(
            in_channels=feedforward_channels,
            out_channels=embed_dim,
            kernel_size=1,
            stride=1,
            bias=True)
        drop = nn.Dropout(ffn_drop)

        layers = [fc1, pe_conv, self.activate, drop, fc2, drop]
        self.layers = nn.Sequential(*layers)
        self.dropout_layer = dropout_layer if dropout_layer!=None else nn.Identity()

    def forward(self, x, identity=None):
        out = nlc_to_nchw(x)
        out = self.layers(out)
        out = nchw_to_nlc(out)
        if identity is None:
            identity = x
        return identity + self.dropout_layer(out)

class EfficientMultiheadAttention(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 dropout_layer=None,
                 batch_first=True,
                 qkv_bias=False,
                 norm=None,
                 sr_ratio=1):
        super().__init__()
        self.batch_first = batch_first
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                in_channels=embed_dim,
                out_channels=embed_dim,
                kernel_size=sr_ratio,
                stride=sr_ratio)
            # The ret[0] of build_norm_layer is norm name.
            self.norm = norm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, attn_drop, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = dropout_layer if dropout_layer!=None else nn.Identity()

    def forward(self, x, identity=None):
        x_q = x
        if self.sr_ratio > 1:
            x_kv = nlc_to_nchw(x)
            x_kv = self.sr(x_kv)
            x_kv = nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x

        if identity is None:
            identity = x_q

        if self.batch_first:
            x_q = x_q.transpose(0, 1)
            x_kv = x_kv.transpose(0, 1)

        out = self.attn(query=x_q, key=x_kv, value=x_kv)[0]

        if self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))


class TransformerBlock(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 feedforward_channels,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 qkv_bias=True,
                 act=None,
                 norm=None,
                 batch_first=True,
                 sr_ratio=1):
        super().__init__()
        self.norm1 = norm(embed_dim)
        self.attn = EfficientMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop_rate,
            proj_drop=drop_rate,
            dropout_layer=DropPath(drop_prob=drop_path_rate),
            batch_first=batch_first,
            qkv_bias=qkv_bias,
            norm=norm,
            sr_ratio=sr_ratio)
        
        self.norm2 = norm(embed_dim)
        self.ffn = MixFFN(
            embed_dim=embed_dim,
            feedforward_channels=feedforward_channels,
            ffn_drop=drop_rate,
            dropout_layer=DropPath(drop_prob=drop_path_rate),
            act=act)
        
    def forward(self, x):
        x = self.attn(self.norm1(x), identity=x)
        x = self.ffn(self.norm2(x), identity=x)
        return x

class CrossEfficientMultiheadAttention(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 dropout_layer=None,
                 batch_first=True,
                 qkv_bias=False,
                 norm=None,
                 sr_ratio=1):
        super().__init__()
        self.batch_first = batch_first
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                in_channels=embed_dim,
                out_channels=embed_dim,
                kernel_size=sr_ratio,
                stride=sr_ratio)
            # The ret[0] of build_norm_layer is norm name.
            self.norm = norm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, attn_drop, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = dropout_layer if dropout_layer!=None else nn.Identity()

    def forward(self, x1, x2, identity=None):
        x_q = x2
        if self.sr_ratio > 1:
            x_kv = nlc_to_nchw(x1)
            x_kv = self.sr(x_kv)
            x_kv = nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x1

        if identity is None:
            identity = x_q

        if self.batch_first:
            x_q = x_q.transpose(0, 1)
            x_kv = x_kv.transpose(0, 1)

        out = self.attn(query=x_q, key=x_kv, value=x_kv)[0]

        if self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))


class CrossTransformerBlock(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 feedforward_channels,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 qkv_bias=True,
                 act=None,
                 norm=None,
                 batch_first=True,
                 sr_ratio=1):
        super().__init__()
        self.norm1 = norm(embed_dim)
        self.attn = CrossEfficientMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop_rate,
            proj_drop=drop_rate,
            dropout_layer=DropPath(drop_prob=drop_path_rate),
            batch_first=batch_first,
            qkv_bias=qkv_bias,
            norm=norm,
            sr_ratio=sr_ratio)
        
        self.norm2 = norm(embed_dim)
        self.ffn = MixFFN(
            embed_dim=embed_dim,
            feedforward_channels=feedforward_channels,
            ffn_drop=drop_rate,
            dropout_layer=DropPath(drop_prob=drop_path_rate),
            act=act)
        
    def forward(self, x1, x2):
        x = self.attn(self.norm1(x1), self.norm1(x2))
        x = self.ffn(self.norm2(x1), self.norm1(x2))
        return x

class PatchEmbed(nn.Module):
    def __init__(self,
                 in_c,
                 embed_dim,
                 kernel_size,
                 stride,
                 dilation=1,
                 bias=True,
                 norm=None):
        super().__init__()
        #暂时不考虑尺寸不匹配问题，需要时再看opencd的
        self.patch_embed = nn.Conv2d(in_channels=in_c,
                                     out_channels=embed_dim,
                                     kernel_size=kernel_size,
                                     stride=stride,
                                     padding=kernel_size//2,
                                     dilation=dilation,
                                     bias=bias)
        if norm!=None:
            self.norm = norm(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.patch_embed(x)
        # out_size = (x.shape[2], x.shape[3])
        x = x.flatten(2).transpose(1, 2)
        if self.norm!=None:
            x = self.norm(x)
        return x

class PatchExpand(nn.Module):
    def __init__(self, in_c, out_c, norm=None):
        super(PatchExpand, self).__init__()
        self.patch_expand = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, bias=False)
        if norm != None:
            self.norm = norm(out_c)
        else:
            self.norm = None
    def forward(self, x):
        x = self.patch_expand(x)
        x = x.flatten(2).transpose(1, 2)
        if self.norm!=None:
            x = self.norm(x)
        return x

class Encoder(nn.Module):
    def __init__(self, 
                 in_c,
                 embed_dim=64,
                 num_layers=[3, 4, 6, 3],
                 num_heads=[1, 2, 4, 8],
                 patch_sizes=[7, 3, 3, 3],
                 strides=[4, 2, 2, 2],
                 sr_ratios=[8, 4, 2, 1],
                 mlp_ratio=4,
                 qkv_bias=True,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act=nn.GELU,
                 norm=nn.LayerNorm,
                 ):
        super(Encoder, self).__init__()

        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(num_layers))
        ]
        cur = 0
        self.layers = nn.ModuleList()
        for i, num_layer in enumerate(num_layers):
            embed_dim_i = embed_dim * num_heads[i]
            patch_embed = PatchEmbed(
                in_c=in_c,
                embed_dim=embed_dim_i,
                kernel_size=patch_sizes[i],
                stride=strides[i],
                norm=nn.LayerNorm)
            layer = nn.ModuleList([
                TransformerBlock(
                    embed_dim=embed_dim_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * embed_dim_i,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx],
                    qkv_bias=qkv_bias,
                    act=act,
                    norm=norm,
                    sr_ratio=sr_ratios[i]) for idx in range(num_layer)
            ])
            norm_tmp = norm(embed_dim_i)
            self.layers.append(nn.ModuleList([patch_embed, layer, norm_tmp]))
            in_c = embed_dim_i
            cur += num_layer

    def forward(self, datas, branchs):
        xss = []
        for bindex in range(branchs):
            x = datas[bindex]
            xs = []
            for i, layer in enumerate(self.layers):
                x = layer[0](x)
                for block in layer[1]:
                    x = block(x)
                x = layer[2](x)
                x = nlc_to_nchw(x)
                xs.append(x)
            xss.append(xs)
        return xss

# 输入4个尺度的特征，外层for循环stage，内层正反向循环multitemporal
# 2(t-1)次i和i±1，依次concat然后用同一个卷积降维
# 该模块不要求mim_decoder和seg_decoder输出的channel相同，该模块channel可以随意。对于mim_decoder，m_outs先down再concat，再和f concat; seg_decoder每个stage进行concat，所以对channel没要求。建议[64, 128,256, 512]？
class xxxx(nn.Module):
    def __init__(self, embed_dims=[64, 128, 256, 512], sr_ratios=[1,1,1,1],
                 mlp_ratio=2, qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 act=nn.GELU, norm=nn.LayerNorm,):
        super(xxxx, self).__init__()
        self.num_inputs = len(embed_dims)
        self.cross_attn = nn.ModuleList([
                CrossTransformerBlock(
                    embed_dim=embed_dims[i],
                    num_heads=1,
                    feedforward_channels=mlp_ratio * embed_dims[i],
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=drop_path_rate,
                    qkv_bias=qkv_bias,
                    act=act,
                    norm=norm,
                    sr_ratio=sr_ratios[i]) for i in range(4)
            ])
        self.mfusion = nn.ModuleList([
            nn.Conv2d(embed_dims[i]*2, embed_dims[i], kernel_size=1, stride=1, bias=False) for i in range(4)
        ])
    def forward(self, deep_f, branchs):
        m_outs = []
        for stage_i in range(self.num_inputs):
            m_out = self.cross_attn[stage_i](nchw_to_nlc(deep_f[0][stage_i]), nchw_to_nlc(deep_f[1][stage_i]))
            for b_idx in range(1, branchs-1):
                m_out = nchw_to_nlc(self.mfusion[stage_i](torch.cat([nlc_to_nchw(m_out), nlc_to_nchw(self.cross_attn[stage_i](nchw_to_nlc(deep_f[b_idx][stage_i]), nchw_to_nlc(deep_f[b_idx+1][stage_i])))], dim=1)))
            for b_idx in range(branchs-1, 0, -1):
                m_out = nchw_to_nlc(self.mfusion[stage_i](torch.cat([nlc_to_nchw(m_out), nlc_to_nchw(self.cross_attn[stage_i](nchw_to_nlc(deep_f[b_idx][stage_i]), nchw_to_nlc(deep_f[b_idx-1][stage_i])))], dim=1)))

            m_outs.append(nlc_to_nchw(m_out))
        return m_outs
    

# 把module的输出融合成一个尺度，然后和F4进行concat，再进行重建
class MIM_Decoder(nn.Module):
    def __init__(self, in_c, shape, embed_dim=64, num_layers=[2,2,2],
                 num_heads=[4,2,1], sr_ratios=[1,2,4],
                 mlp_ratio=2, qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 act=nn.GELU, norm=nn.LayerNorm,):
        super(MIM_Decoder, self).__init__()

        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(num_layers))
        ]
        cur = 0
        self.m_down = nn.ModuleList()
        self.m_fusion = nn.ModuleList()
        self.fm_fusion = nn.ModuleList()
        self.layers = nn.ModuleList()
        for i, num_layer in enumerate(num_layers):
            embed_dim_i = embed_dim * num_heads[i] # 这里是channel数，只有3个stage
            patch_expand = PatchExpand(in_c, embed_dim_i, norm=norm)
            layer = nn.ModuleList([
                TransformerBlock(
                    embed_dim=embed_dim_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * embed_dim_i,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx],
                    qkv_bias=qkv_bias,
                    act=act,
                    norm=norm,
                    sr_ratio=sr_ratios[i]) for idx in range(num_layer)
            ])
            norm_tmp = norm(embed_dim_i)
            self.layers.append(nn.ModuleList([patch_expand, layer, norm_tmp]))
            in_c = embed_dim_i
            cur += num_layer
        self.head = nn.Sequential(
            nn.ConvTranspose2d(in_channels=embed_dim * num_heads[-1], 
                               out_channels=embed_dim//2, 
                               kernel_size=4, stride=4, bias=False),
            nn.LayerNorm([embed_dim//2]+shape),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, 3, kernel_size=1)
        )
    def forward(self, deep_f, m_outs):
        for out in m_outs:
            out = self.m_down(out)
        m_out = self.m_fusion(torch.cat(m_outs, dim=1))
        x = self.fm_fusion(torch.cat([m_out, deep_f], dim=1))
        
        for layer in self.layers:
            x = layer[0](x)
            for block in layer[1]:
                x = block(x)
            x = layer[2](x)
            x = nlc_to_nchw(x)
        return self.head(x)

class SegDecoder(nn.Module):
    def __init__(self, in_channels, uniform_c, shape):
        super(SegDecoder, self).__init__()
        self.num_inputs = len(in_channels)
        self.fm_fusion = nn.ModuleList()
        for i in range(self.num_inputs):
            self.fm_fusion.append(
                nn.Sequential(
                    nn.Conv2d(in_channels=in_channels[i]*2, 
                                out_channels=in_channels[i], 
                                kernel_size=1, bias=False),
                    nn.LayerNorm([in_channels[i]]+shape[i]),
                    nn.GELU(),
                )
            )
        
        self.channel_unify = nn.ModuleList()
        for i in range(self.num_inputs):
            self.channel_unify.append(
                nn.Sequential(
                    nn.Conv2d(in_channels=in_channels[i], out_channels=uniform_c,kernel_size=1),
                    nn.LayerNorm([uniform_c]+shape[i]),
                    nn.GELU()
                )
            )
        self.shape_unify = nn.ModuleList()
        for i in range(1, self.num_inputs):
            self.shape_unify.append(
                nn.Sequential(
                    torch.nn.ConvTranspose2d(uniform_c, uniform_c, kernel_size=2**i, stride=2**i, bias=False),
                    nn.LayerNorm([uniform_c]+shape[0]),
                    nn.GELU()
                )
            )
        self.shape_unify.insert(0, nn.Identity()) 
        self.cat_conv = nn.Sequential(
                            nn.Conv2d(in_channels=uniform_c*self.num_inputs, out_channels=uniform_c//2,kernel_size=1),
                            nn.LayerNorm([uniform_c//2]+shape[0]),
                            nn.GELU()
                        )
        
    def forward(self, features, m_outs, branchs):
        outs = []
        for b_idx in range(branchs):
            for i in range(self.num_inputs):
                features[b_idx][i] = self.fm_fusion[i](torch.cat([m_outs[i], features[b_idx][i]], dim=1))
                features[b_idx][i] = self.channel_unify[i](features[b_idx][i])
                features[b_idx][i] = self.shape_unify[i](features[b_idx][i])
            outs.append(self.cat_conv(torch.cat(features[b_idx], dim=1)))

        return outs


class SegHead(nn.Module):
    def __init__(self, embed_dim, out_c, shape):
        super(SegHead, self).__init__()
        self.discriminator = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=1),
            nn.Conv2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=3, padding=(3 - 1) // 2, groups=embed_dim),
            nn.GELU(),
            nn.Conv2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=1),
            nn.LayerNorm([embed_dim]+shape),
            nn.GELU(),
        )
        shape = [i*4 for i in shape]
        self.seg = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim//4, kernel_size=4, stride=4, bias=False),
            nn.LayerNorm([embed_dim//4]+shape),
            nn.GELU(),
            nn.Conv2d(embed_dim//4, out_c, kernel_size=1),
        )

    def forward(self, datas, branchs):
        for b_idx in range(branchs):
            datas[b_idx] = self.seg(self.discriminator(datas[b_idx]))
        return datas


class SegNet(nn.Module):
    def __init__(self, in_c, branchs, embed_dim=64, shape=[[64,64],[32,32],[16,16],[8,8]],
                 num_layers=[3, 4, 6, 3], num_heads=[1, 2, 4, 8],
                 sr_ratios=[8, 4, 2, 1], mlp_ratio=4,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 uniform_c = 128, out_c=10):
        super(SegNet, self).__init__()

        self.branchs = branchs
        self.encoder = Encoder(in_c=in_c, embed_dim=embed_dim, 
                               num_layers=num_layers, num_heads=num_heads,
                               sr_ratios=sr_ratios, mlp_ratio=mlp_ratio,
                               drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, 
                               drop_path_rate=drop_path_rate)
        in_channels = [embed_dim*i for i in num_heads]
        self.xxxx = xxxx(embed_dims=in_channels)
        self.detecor = SegDecoder(in_channels, uniform_c=uniform_c, shape=shape)
        self.head = SegHead(uniform_c//2, out_c, shape=shape[0])
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            nn.init.normal_(m.weight, mean=0, std=torch.sqrt( torch.tensor(2.0 / fan_out) ))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, datas, device='cpu'):
        xs = []
        for idx in range(len(datas)//3):
            xs.append(datas[3*idx].to(device))

        xs = self.encoder(xs, self.branchs)
        m_outs = self.xxxx(xs, self.branchs)
        xs = self.detecor(xs, m_outs, self.branchs)
        return self.head(xs, self.branchs)

    def get_label(self, datas, device):
        ys = []
        for idx in range(len(datas)//3):
            ys.append(datas[3*idx+2].to(device))
        return ys





