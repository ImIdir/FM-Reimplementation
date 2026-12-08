import os 
import torch
import torch.nn as nn


def time_embedding(t,embedding_dim):
    half=embedding_dim//2
    t=t.unsqueeze(1)        
    i=torch.arange(half, device=t.device)
    i=i.unsqueeze(0)
    frequ_i=10000**(-i/half)
    angle=1000*frequ_i*t
    sinus=torch.sin(angle)
    cosinus=torch.cos(angle)
    return torch.cat([sinus,cosinus],dim=1)

class Resblock(nn.Module):
    def __init__(self,in_channels,out_channels,time_dim,num_groups=32):
        super().__init__()
        self.normalization1=nn.GroupNorm(num_groups, in_channels)
        self.activation=nn.SiLU()
        self.convolution1=nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.linear=nn.Linear(time_dim,out_channels)
        self.normalization2=nn.GroupNorm(num_groups, out_channels)
        self.convolution2=nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)

        if in_channels==out_channels:
            self.shortcut=nn.Identity()
        else :
            self.shortcut=nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self,x,time_vector):
        y=self.convolution1(self.activation(self.normalization1(x)))
        T=self.linear(self.activation(time_vector))
        T=T.unsqueeze(-1).unsqueeze(-1)
        y=y+T 
        y=self.convolution2(self.activation(self.normalization2(y))) 
        return y+self.shortcut(x)     




class UNet(nn.Module):
    def __init__(self,base_channels,multipliers,in_channel,depth,num_groups=32):
        super().__init__()
        self.skip_channels_count=[]
        self.base_channels=base_channels
        self.MLP=nn.Sequential(nn.Linear(base_channels, 4*base_channels), nn.SiLU(),nn.Linear(4*base_channels, 4*base_channels))
        self.conv_in=nn.Conv2d(in_channel, base_channels, kernel_size=3, stride=1, padding=1)
        ch=base_channels
        self.skip_channels_count.append(ch)
        self.down=nn.ModuleList()
        self.up=nn.ModuleList()

        for level,mult in enumerate(multipliers):
            if level != len(multipliers)-1:
                for _ in range(depth):
                    out=base_channels*mult
                    self.down.append(Resblock(ch,out,4*base_channels,num_groups))
                    ch=out
                    self.skip_channels_count.append(ch)
                self.down.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1))
                self.skip_channels_count.append(ch)

            else:
                for _ in range(depth):
                    out=base_channels*mult
                    self.down.append(Resblock(ch,out,4*base_channels,num_groups))
                    ch=out
                    self.skip_channels_count.append(ch)

        self.mid1 = Resblock(ch, ch, 4*base_channels)
        self.mid2 = Resblock(ch, ch, 4*base_channels)


        for level,mult in reversed(list(enumerate(multipliers))):
            out=base_channels*mult
            for _ in range(depth+1):
                skip_ch=self.skip_channels_count.pop()
                self.up.append(Resblock(ch+skip_ch,out,4*base_channels,num_groups))
                ch=out
            if level!=0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, kernel_size=3, padding=1)))
        self.conv_out=nn.Sequential(nn.GroupNorm(num_groups, ch),nn.SiLU(),nn.Conv2d(ch, in_channel, kernel_size=3, stride=1, padding=1, bias=True))

    def forward(self,x,t):
        time_vec=self.MLP(time_embedding(t,self.base_channels))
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
        h=self.mid2(h,time_vec)
        for layer in self.up:
            if  isinstance(layer,Resblock):
                h=torch.cat([h, skip.pop()], dim=1)
                h=layer(h,time_vec)
            else:
                h=layer(h)
        return self.conv_out(h)

