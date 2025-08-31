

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

class ChannelExchange(nn.Module):
    def __init__(self, in_c, ratio=16):
        super(ChannelExchange, self).__init__()
        self.in_c = in_c
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fusion = nn.Conv2d(in_c*2, in_c, 1, bias=False)
        self.fc1 = nn.Conv2d(in_c, in_c // ratio, 1, bias=False)
        self.gelu1 = nn.GELU()
        self.fc2 = nn.Conv2d(in_c // ratio, in_c, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2, ia_ratio=0.25):
        if ia_ratio == 0.:
            return x1, x2
        B = x1.shape[0]
        x = torch.concat([x1.clone(), x2.clone()], dim=1)
        x = self.fusion(x)
        avg_out = self.fc2(self.gelu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.gelu1(self.fc1(self.max_pool(x))))
        attns = self.sigmoid(avg_out + max_out)

        broadcast_mask = torch.zeros_like(x1).bool()
        for idx in range(B):
            _, ex_channels = attns[idx].view(self.in_c).topk(int(ia_ratio * self.in_c), largest=True)
            broadcast_mask[idx, ex_channels, ...] = True
        x1e, x2e = x1.clone(), x2.clone()
        x1e[broadcast_mask], x2e[broadcast_mask] = x2[broadcast_mask], x1[broadcast_mask]
        return x1e, x2e



# tensor[B,:,[ws],[hs]]是不可行的，可以对attn矩阵找到25%的阈值，大于阈值的为True，其他为False
# 不分块其实挺好，让注意力自己决定要不要分块
class SpatialExchange(nn.Module):
    def __init__(self, in_c, kernel_size=7):
        super(SpatialExchange, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.fusion = nn.Conv2d(in_c*2, in_c, 1, bias=False)
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)  # 7,3     3,1
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2, ia_ratio=0.25):
        if ia_ratio == 0.:
            return x1, x2
        x = torch.concat([x1.clone(), x2.clone()], dim=1)
        x = self.fusion(x)
        B,C,W,H = x.shape
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        attns = self.sigmoid(self.conv1(x))

        broadcast_mask = torch.zeros_like(x1).bool()
        for idx in range(B):
            threshold_value = attns[idx].view(W * H).topk(int(ia_ratio * W * H), largest=True)[0].min()
            broadcast_mask[idx, :, attns[idx,...].squeeze()>=threshold_value] = True
        x1e, x2e = x1.clone(), x2.clone()
        x1e[broadcast_mask], x2e[broadcast_mask] = x2[broadcast_mask], x1[broadcast_mask]
        return x1e, x2e

class NoneEx(nn.Module):
    def __init__(self):
        super(NoneEx, self).__init__()
        self.ex = nn.Identity()
    def forward(self, x1, x2, ex_ratio=0):
        return self.ex(x1), self.ex(x2)

class Encoder(nn.Module):
    def __init__(self, 
                 in_c=3,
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
                 norm=nn.LayerNorm):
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

class Reconstructor(nn.Module):
    def __init__(self, in_c, out_c, shape, embed_dim=64, num_layers=[2,2,2],
                 num_heads=[4,2,1], sr_ratios=[1,2,4],
                 mlp_ratio=2, qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 act=nn.GELU, norm=nn.LayerNorm,):
        super(Reconstructor, self).__init__()

        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(num_layers))
        ]
        cur = 0
        self.layers = nn.ModuleList()
        for i, num_layer in enumerate(num_layers):
            embed_dim_i = embed_dim * num_heads[i]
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
            nn.Conv2d(embed_dim//2, out_c, kernel_size=1)
        )
    def forward(self, deep_fs, branchs):
        xrs = []
        for bindex in range(branchs):
            deep_f = deep_fs[bindex]
            for layer in self.layers:
                deep_f = layer[0](deep_f)
                for block in layer[1]:
                    deep_f = block(deep_f)
                deep_f = layer[2](deep_f)
                deep_f = nlc_to_nchw(deep_f)
            xrs.append(self.head(deep_f))
        return xrs

class SRNet(nn.Module):
    def __init__(self, in_c=3, branchs=1, embed_dim=64, shape=[256,256],
                 num_layers=[3, 4, 6, 3], num_heads=[1, 2, 4, 8],
                 sr_ratios=[8, 4, 2, 1], mlp_ratio=4,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 rs_num_layers=[2,2,2], rs_mlp_ratio=2):
        super().__init__()
        self.mask_ratio = 0.4
        self.branchs = branchs
        self.encoder = Encoder(in_c=in_c, embed_dim=embed_dim, 
                               num_layers=num_layers, num_heads=num_heads,
                               sr_ratios=sr_ratios, mlp_ratio=mlp_ratio,
                               drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, 
                               drop_path_rate=drop_path_rate)
        self.decoder = Reconstructor(in_c=embed_dim*num_heads[-1], out_c=in_c, shape=shape, 
                                     embed_dim=embed_dim, num_layers=rs_num_layers,
                                     mlp_ratio=rs_mlp_ratio)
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
            fan_out = m.kernel_size[0] * m.kernel_size[
                1] * m.out_channels
            fan_out //= m.groups
            nn.init.normal_(m.weight, mean=0, std=torch.sqrt( torch.tensor(2.0 / fan_out) ))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def random_mask(self, xs, device, patch_size=16):
        img_size = xs[0].shape[2]
        num_row_patch = img_size//patch_size
        num_patches = num_row_patch**2
        len_mask = int(num_patches * self.mask_ratio)
        mask_indices = torch.randperm(num_patches)[:len_mask]
        mask_patch = torch.nn.Parameter(torch.zeros(1, xs[0].shape[1], patch_size, patch_size))
        mask_idx_matix = torch.zeros(1, 1, img_size, img_size).to(device)
        for idx in mask_indices:
            row = idx//num_row_patch
            col = idx%num_row_patch
            for x in xs:
                x[:, :, row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = mask_patch.repeat(1,1,1,1)
            mask_idx_matix[0, 0, row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = 1.

        return xs, mask_idx_matix

    def loss_forward(self, xs, xms, branchs, mask_idx_matix, device):
        loss = torch.zeros_like(xs[0])
        for b in range(branchs):
            loss += (xs[b] - xms[b])**2
            
        loss = (loss*mask_idx_matix).sum() / mask_idx_matix.sum() #除以b*c*img_size*img_size是算均值，这样是算mask部分的均值
        return loss

    def forward(self, xs, device='cpu'):
        xs = [x.to(device) for x in xs]
        xms, mask_idx_matix = self.random_mask([ x.clone() for x in xs ], device=device)
        xms = self.encoder(xms, self.branchs)
        xms = self.decoder([ x[-1] for x in xms ], self.branchs)
        return xms
        return self.loss_forward(xs, xms, self.branchs, mask_idx_matix, device=device)

