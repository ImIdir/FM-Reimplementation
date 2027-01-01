import os 
import torch
import torch.nn as nn


def time_embedding(t,embedding_dim):
    if embedding_dim < 2:
        raise ValueError("embedding_dim must be at least 2")
    if t.ndim == 2 and t.shape[1] == 1:
        t = t[:, 0]
    if t.ndim != 1:
        raise ValueError("Expected one time per image, shaped [B] or [B, 1]")
    half=embedding_dim//2
    t=t.unsqueeze(1)        
    i=torch.arange(half, device=t.device)
    i=i.unsqueeze(0)
    frequ_i=10000**(-i/half)
    angle=1000*frequ_i*t
    sinus=torch.sin(angle)
    cosinus=torch.cos(angle)
    embedding = torch.cat([sinus,cosinus],dim=1)
    if embedding_dim % 2:
        embedding = nn.functional.pad(embedding, (0, 1))
    return embedding

class Resblock(nn.Module):
    def __init__(self,in_channels,out_channels,time_dim,num_groups=32):
        super().__init__()
        self.normalization1=nn.GroupNorm(num_groups, in_channels)
        self.activation=nn.SiLU()
        self.convolution1=nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        # AdaGN (ADM, section 3.1) : la Linear donne scale et shift, donc 2*out_channels
        self.linear=nn.Linear(time_dim,2*out_channels)
        self.normalization2=nn.GroupNorm(num_groups, out_channels)
        self.convolution2=nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        # Init a zero (code ADM, zero_module) : au depart le bloc = shortcut(x)
        nn.init.zeros_(self.convolution2.weight)
        nn.init.zeros_(self.convolution2.bias)

        if in_channels==out_channels:
            self.shortcut=nn.Identity()
        else :
            self.shortcut=nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self,x,time_vector):
        y=self.convolution1(self.activation(self.normalization1(x)))
        T=self.linear(self.activation(time_vector))
        T=T.unsqueeze(-1).unsqueeze(-1)
        scale,shift=T.chunk(2,dim=1)
        y=self.normalization2(y)*(1+scale)+shift
        y=self.convolution2(self.activation(y))
        return y+self.shortcut(x)     




class AttentionBlock(nn.Module):
    """Self-attention sur les H*W positions d'une carte de caractéristiques."""

    def __init__(self, channels, num_heads=4, num_head_channels=-1, num_groups=32):
        super().__init__()
        if num_groups <= 0 or channels <= 0 or channels % num_groups:
            raise ValueError("channels must be positive and divisible by num_groups")
        if num_head_channels != -1:
            if num_head_channels <= 0 or channels % num_head_channels:
                raise ValueError("channels must be divisible by a positive num_head_channels")
            num_heads = channels // num_head_channels
        if num_heads <= 0 or channels % num_heads:
            raise ValueError("channels must be divisible by a positive num_heads")

        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(num_groups, channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj_out = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        batch, channels, height, width = x.shape
        positions = height * width
        tokens = self.norm(x).flatten(2).transpose(1, 2)  # [B, HW, C]
        # Trois projections distinctes regroupées en un appel linéaire.
        qkv = self.qkv(tokens).reshape(batch, positions, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # chacune [B, h, HW, d]
        # Deux facteurs d^(-1/4) donnent 1/sqrt(d) dans le produit scalaire.
        scale = self.head_dim ** -0.25
        scores = (query * scale) @ (key * scale).transpose(-1, -2)
        softmax_dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
        weights = scores.softmax(dim=-1, dtype=softmax_dtype).to(value.dtype)
        context = weights @ value
        merged = context.transpose(1, 2).reshape(batch, positions, channels)
        update = self.proj_out(merged).transpose(1, 2).reshape_as(x)
        return x + update


class AttentiveResblock(Resblock):
    """Le ResBlock et son attention occupent ensemble une entrée de down/up."""

    def __init__(self, in_channels, out_channels, time_dim, num_groups, num_heads, num_head_channels):
        super().__init__(in_channels, out_channels, time_dim, num_groups)
        self.attention = AttentionBlock(out_channels, num_heads, num_head_channels, num_groups)

    def forward(self, x, time_vector):
        return self.attention(super().forward(x, time_vector))


class UNet(nn.Module):
    def __init__(self,base_channels,multipliers,in_channel,depth,num_groups=32, *,
                 image_size=32, attention_resolutions=(16,), num_heads=4, num_head_channels=64):
        super().__init__()
        self.skip_channels_count=[]
        self.base_channels=base_channels
        self.MLP=nn.Sequential(nn.Linear(base_channels, 4*base_channels), nn.SiLU(),nn.Linear(4*base_channels, 4*base_channels))
        self.conv_in=nn.Conv2d(in_channel, base_channels, kernel_size=3, stride=1, padding=1)
        ch=base_channels
        self.skip_channels_count.append(ch)
        self.down=nn.ModuleList()
        self.up=nn.ModuleList()

        # Tailles spatiales en pixels, comme dans le tableau 3 du papier.
        if not multipliers or image_size <= 0 or image_size % (2 ** (len(multipliers) - 1)):
            raise ValueError("image_size must support every downsampling level")
        self.image_size = image_size
        resolutions= [image_size // (2 ** level) for level in range(len(multipliers))]
        attention_resolutions= set(attention_resolutions)
        if not attention_resolutions.issubset(resolutions):
            raise ValueError("attention_resolutions must be spatial sizes reached by the UNet")

        def level_block(level, in_ch, out_ch):
            if resolutions[level] in attention_resolutions:
                return AttentiveResblock(in_ch, out_ch, 4*base_channels, num_groups, num_heads, num_head_channels)
            return Resblock(in_ch, out_ch, 4*base_channels, num_groups)

        for level,mult in enumerate(multipliers):
            if level != len(multipliers)-1:
                for _ in range(depth):
                    out=base_channels*mult
                    self.down.append(level_block(level, ch, out))
                    ch=out
                    self.skip_channels_count.append(ch)
                self.down.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1))
                self.skip_channels_count.append(ch)

            else:
                for _ in range(depth):
                    out=base_channels*mult
                    self.down.append(level_block(level, ch, out))
                    ch=out
                    self.skip_channels_count.append(ch)

        self.mid1 = Resblock(ch, ch, 4*base_channels, num_groups)
        self.mid_attention=AttentionBlock(ch,num_heads,num_head_channels,num_groups)
        self.mid2 = Resblock(ch, ch, 4*base_channels, num_groups)


        for level,mult in reversed(list(enumerate(multipliers))):
            out=base_channels*mult
            for _ in range(depth+1):
                skip_ch=self.skip_channels_count.pop()
                self.up.append(level_block(level, ch+skip_ch, out))
                ch=out
            if level!=0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, kernel_size=3, padding=1)))
        self.conv_out=nn.Sequential(nn.GroupNorm(num_groups, ch),nn.SiLU(),nn.Conv2d(ch, in_channel, kernel_size=3, stride=1, padding=1, bias=True))
        # Init a zero de la derniere conv (code ADM, zero_module)
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(self,x,t):
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("Input spatial size must match configured image_size")
        embedding = time_embedding(t, self.base_channels)
        if embedding.shape[0] != x.shape[0]:
            raise ValueError("Expected one time per image")
        time_vec = self.MLP(embedding.to(self.MLP[0].weight))
        h=self.conv_in(x)
        skip=[h]
        for layer in self.down:
            if isinstance(layer,Resblock):
                h=layer(h,time_vec)
                skip.append(h)
            else :
                h=layer(h)
                skip.append(h)  

        h=self.mid1(h,time_vec) 
        h=self.mid_attention(h)
        h=self.mid2(h,time_vec)
        for layer in self.up:
            if  isinstance(layer,Resblock):
                h=torch.cat([h, skip.pop()], dim=1)
                h=layer(h,time_vec)
            else:
                h=layer(h)
        return self.conv_out(h)

