"""A from-scratch implementation of MobileNetV2 paper ( for educational purposes ).
Paper
    MobileNetV2: Inverted Residuals and Linear Bottlenecks - https://arxiv.org/abs/1801.04381
author : shubham.aiengineer@gmail.com
"""
import torch
from torch import nn
 
class ConvNormReLUBlock(nn.Module):
    """ConvNormReLUBlock =  Conv + BN + ReLU6"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: list, stride: int = 1,padding: int = 0, groups: int = 1, activation: bool = nn.ReLU6):
        """
        Args:
            in_channels (int): Input channels
            out_channels (int): Output channels
            kernel_size (list): Kernel size parameter for convolution
            stride (int, optional): Stride parameter for convolution. Defaults to 1.
            padding (int, optional): Padding parameter for convolution. Defaults to 0.
            groups (int, optional): Number of blocked connections from input channel to output channel for convolution. Defaults to 1.
            activation (bool, optional): Activation function to use. Defaults to nn.ReLU6.
        """
 
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,padding=padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = activation()
 
    def forward(self, x):
        """Perform forward pass."""
 
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
 
        return x
 
class InverseResidualBlock(nn.Module):
    """InverseResidualBlock = PWConv + DWConv + PWConv"""
    def __init__(self, in_channels: int, out_channels: int, expansion_factor: int = 6, stride: int = 1):
        """
        Args:
            in_channels (int): Input channels
            out_channels (int): Output channels
            expansion_factor (int, optional): Calculating the input & output channel for depthwise convolution by multiplying the expansion factor with input channels. Defaults to 6.
            stride (int, optional): Stride paramemeter for depthwise convolution. Defaults to 1.
        """
 
        super().__init__()
 
        hidden_channels = in_channels * expansion_factor
        self.residual = (in_channels == out_channels) and (stride == 1)
        # PWConv： kernel = （1,1）
        self.pointwise_conv1 = (
            ConvNormReLUBlock(in_channels, hidden_channels, (1, 1))
            if in_channels != hidden_channels
            else nn.Identity() #  If it's not the first layer, then we need to add a 1x1 convolutional layer to expand the number of channels
        )
        # DWConv： groups = hidden_channels
        self.depthwise_conv = ConvNormReLUBlock(hidden_channels, hidden_channels, (3, 3), stride=stride, padding=1, groups=hidden_channels)
        # PWConv： kernel = （1,1）
        self.pointwise_conv2 = ConvNormReLUBlock(hidden_channels, out_channels, (1, 1), activation=nn.Identity)
 
    def forward(self, x):
        """Perform forward pass."""
        identity = x
 
        x = self.pointwise_conv1(x)
        x = self.depthwise_conv(x)
        x = self.pointwise_conv2(x)
 
        if self.residual:
            x = torch.add(x, identity)
 
        return x
 
class MobileNetV2(nn.Module):
    """MobileNetV2"""
    def __init__(self, input_channel: int = 3):
        """
        Args:
            input_channel (int, optional): Input channels in first conv layer. Defaults to 3.
        """
        super().__init__()
 
        # The configuration of MobileNetV2
        # Input channels, Expansion factor, Output channels, Repeat, Stride,
        config = (
            (32, 1, 16, 1, 1),      # Stage1
            (16, 6, 24, 2, 2),      # Stage2
            (24, 6, 32, 3, 2),      # Stage3
            (32, 6, 64, 4, 2),      # Stage4
            (64, 6, 96, 3, 1),      # Stage5
            (96, 6, 160, 3, 2),     # Stage6
            (160, 6, 320, 1, 1),    # Stage7
        )
        # Stage 0
        self.model = nn.Sequential(ConvNormReLUBlock(input_channel, 32, (3, 3), stride=2))
 
        for in_channels, expansion_factor, out_channels, repeat, stride in config:
            for _ in range(repeat):
                self.model.append(
                    InverseResidualBlock(in_channels=in_channels, out_channels=out_channels, expansion_factor=expansion_factor, stride=stride)
                )
                in_channels = out_channels
                stride = 1
 
        self.index = [24, 32, 96, 320]
        self.width_list = [i.size(1) for i in self.forward(torch.randn(1, 3, 640, 640))]
 
    def forward(self, x):
        """Perform forward pass."""
        results = [None, None, None, None]
 
        for model in self.model:
            x = model(x)
            if x.size(1) in self.index:
                position = self.index.index(x.size(1))  # Find the position in the index list
                results[position] = x
            #results.append(x)
        return results
