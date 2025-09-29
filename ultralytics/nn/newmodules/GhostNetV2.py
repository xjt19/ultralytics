# 2020.11.06-Changed for building GhostNetV2
#            Huawei Technologies Co., Ltd. <foss@huawei.com>
"""
Creates a GhostNet Model as defined in:
GhostNet: More Features from Cheap Operations By Kai Han, Yunhe Wang, Qi Tian, Jianyuan Guo, Chunjing Xu, Chang Xu.
https://arxiv.org/abs/1911.11907
Modified from https://github.com/d-li14/mobilenetv3.pytorch and https://github.com/rwightman/pytorch-image-models
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    It can be seen here:
    https://github.com/tensorflow/models/blob/master/research/slim/nets/mobilenet/mobilenet.py
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class SqueezeExitationBlock(nn.Module):
    """SqueezeExitationBlock"""
    def __init__(self, in_channels):
        """
        Args:
            in_channels (int):  Input channels.
        """
        super().__init__()
        reduced_channels = _make_divisible(in_channels // 4, 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_reduce = nn.Conv2d(in_channels, reduced_channels, 1)
        self.act1 = nn.ReLU()
        self.conv_expand = nn.Conv2d(reduced_channels, in_channels, 1)
        self.act2 = nn.Hardsigmoid()
 
    def forward(self, x):
        identity = x
        x = self.avg_pool(x)
        x = self.conv_reduce(x)
        x = self.act1(x)
        x = self.conv_expand(x)
        x = self.act2(x)
        x = identity * x
        return x
 
class ConvNormActBlock(nn.Module):
    """ConvNormActBlock = Conv + BN + Act"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, activation=nn.ReLU):
        """
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            kernel_size (list): Size of the convolutional kernel
            stride (int, optional): Stride of the convolutional kernel. Defaults to 1.
            activation (torch.nn, optional): Activation function. Defaults to nn.Hardswish.
        """
        super().__init__()
        # bias is false because we are using batch normalization, which already has bias
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = activation()
 
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x 
    
class GhostModuleV2(nn.Module):
    """GhostModuleV2 = intrinsic + ghost + DFCatt"""
    def __init__(self, in_channels, out_channels, kernel_size=1, expansion_size=2, dw_size=3, stride=1, use_ReLU=True, mode='original'):
        """
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            kernel_size (list): Size of the convolutional kernel
            expansion_size (int, optional): Size of the expansion factor(from intrinsic_features_channels to out_channels). Defaults to 2.
            dw_size (int): Size of the depthwise convolutional kernel. Defaults to 3.
            stride (int, optional): Stride of the convolutional kernel. Defaults to 1.
            use_ReLU (bool): Whether to use ReLU activation function or not. Defaults to True.
            mode (str): Whether to use(V2) DFC attention or not(V1). Defaults to original.
        """
        super().__init__()
        self.mode = mode
        self.gate_fn = nn.Sigmoid()
        self.out_channels = out_channels
        intrinsic_channels = math.ceil(out_channels / expansion_size)
        ghost_channels = intrinsic_channels * (expansion_size - 1)

        self.intrinsic_conv = nn.Sequential(
            nn.Conv2d(in_channels, intrinsic_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(intrinsic_channels),
            nn.ReLU(inplace=True) if use_ReLU else nn.Identity(),
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(intrinsic_channels, ghost_channels, dw_size, 1, dw_size // 2, groups=intrinsic_channels, bias=False),
            nn.BatchNorm2d(ghost_channels),
            nn.ReLU(inplace=True) if use_ReLU else nn.Identity(),
        )
        if self.mode in ['attention']:
            self.short_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.Conv2d(out_channels, out_channels, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=out_channels, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.Conv2d(out_channels, out_channels, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=out_channels, bias=False),
                nn.BatchNorm2d(out_channels),
            )
 
    def forward(self, x):
        # same as GhostModuleV1
        if self.mode in ['original']:
            x1 = self.intrinsic_conv(x)
            x2 = self.cheap_operation(x1)
            out = torch.cat([x1, x2], dim=1)
            return out[:, :self.out_channels, :, :]
        # GhostModuleV2 = GhostModuleV1 + DFC attention
        elif self.mode in ['attention']:
            res = self.short_conv(F.avg_pool2d(x, kernel_size=2, stride=2))
            x1 = self.intrinsic_conv(x)
            x2 = self.cheap_operation(x1)
            out = torch.cat([x1, x2], dim=1)
            return out[:, :self.out_channels, :, :] * F.interpolate(self.gate_fn(res), size=(out.shape[-2], out.shape[-1]),
                                                           mode='nearest')
 
 
class GhostBottleNeckBlockV2(nn.Module):
    """ GhostBottleneckV2"""
    def __init__(self, in_channels, hidden_channels, out_channels, dw_size=3, stride=1, use_se=0, layer_id=None):
        """
        Args:
            in_channels (int): Number of input channels
            hidden_channels (int): Number of hidden channels
            out_channels (int): Number of output channels
            dw_size (list): Size of the convolutional kernel(DWConv)
            stride (int, optional): Stride of the convolutional kernel. Defaults to 1.
            use_se (int, optional): SEblock ratio.. Defaults to 0.
        """
        super().__init__()
        self.use_se = use_se
        self.stride = stride
 
        # Point-wise expansion
        if layer_id <= 1:
            self.ghost1 = GhostModuleV2(in_channels, hidden_channels, use_ReLU=True, mode='original')
        else:
            self.ghost1 = GhostModuleV2(in_channels, hidden_channels, use_ReLU=True, mode='attention')
 
        # Depth-wise convolution
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(hidden_channels, hidden_channels, dw_size, stride=stride,
                                     padding=(dw_size - 1) // 2, groups=hidden_channels, bias=False)
            self.bn_dw = nn.BatchNorm2d(hidden_channels)
 
        # Squeeze-and-excitation
        if self.use_se:
            self.se = SqueezeExitationBlock(hidden_channels)
        else:
            self.se = None
 
        self.ghost2 = GhostModuleV2(hidden_channels, out_channels, use_ReLU=False, mode='original')
 
        # shortcut
        if (in_channels == out_channels and self.stride == 1):
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, dw_size, stride=stride,
                          padding=(dw_size - 1) // 2, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
 
    def forward(self, x):
        residual = x
        x = self.ghost1(x)
        if self.stride > 1:
            x = self.conv_dw(x)
            x = self.bn_dw(x)
        if self.se is not None:
            x = self.se(x)
        x = self.ghost2(x)
        x += self.shortcut(residual)
        return x
 
 
class GhostNetV2(nn.Module):
    def __init__(self, num_classes=1000, width=1.0, dropout=0.2):
        """
        Args:
        n_classes (int): Number of output neuron in last layer. Default 1000
        width (float)[0, 1]: A float parameter for layer width, between 0 and 1. Default is 1.0.
        dropout (float)[0, 1] : A float parameter for dropout, between 0 and 1. Default is 0.2.
        """
        super().__init__()
        cfgs = (
            # kernel_size, exp_size, out, use_se, stride
            # Stage 1
            (3, 16, 16, 0, 1),
            # Stage 2
            (3, 48, 24, 0, 2),
            (3, 72, 24, 0, 1),
            # Stage 3
            (5, 72, 40, 1, 2),
            (5, 120, 40, 1, 1),
            # Stage 4
            (3, 240, 80, 0, 2),
            (3, 200, 80, 0, 1),
            (3, 184, 80, 0, 1),
            (3, 184, 80, 0, 1),
            (3, 480, 112, 1, 1),
            (3, 672, 112, 1, 1),
            # Stage 5
            (5, 672, 160, 1, 2),
            (5, 960, 160, 0, 1),
            (5, 960, 160, 1, 1),
            (5, 960, 160, 0, 1),
            (5, 960, 160, 1, 1)
        )
        self.width = width
        self.dropout = dropout

        # Stage 0: stem process
        stem_channel = _make_divisible(16 * self.width, 4)
        self.stem = nn.Sequential(nn.Conv2d(3, stem_channel, 3, 2, 1, bias=False), nn.BatchNorm2d(stem_channel), nn.ReLU())
        input_channel = stem_channel

        # Stage 0-last: building inverted residual blocks
        self.model = nn.Sequential()
        block = GhostBottleNeckBlockV2
        layer_id = 0
        for (kernel_size, exp, out, use_se, stride) in cfgs:
            output_channel = _make_divisible(out * self.width, 4)
            hidden_channel = _make_divisible(exp * self.width, 4)
            self.model.append(
                block(input_channel, hidden_channel, output_channel, kernel_size, stride, use_se=use_se, layer_id=layer_id)
            )
            input_channel = output_channel
            layer_id += 1

        output_channel = _make_divisible(exp * self.width, 4)
        # Stage last:
        self.model.append(nn.Sequential(ConvNormActBlock(input_channel, output_channel, 1)))
        
        self.index = [24, 40, 112, 960]
        # (batch, feature_channel_width, height, width) = (N, C, H, W)
        self.width_list = [i.size(1) for i in self.forward(torch.randn(1, 3, 640, 640))]

    def forward(self, x):
        """Perform forward pass."""
        results = [None, None, None, None]
        x = self.stem(x)

        for model in self.model:
            x = model(x)
            if self.dropout > 0.:
                x = F.dropout(x, p=self.dropout, training=self.training)
            # for loop:save the last layer with channel_width in self.index
            if x.size(1) in self.index:
                position = self.index.index(x.size(1))  # Find the position in the index list
                results[position] = x
        return results
