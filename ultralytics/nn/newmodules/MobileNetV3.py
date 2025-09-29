"""A from-scratch implementation of MobileNetV3 paper ( for educational purposes ).
Paper
    Searching for MobileNetV3 - https://arxiv.org/abs/1905.02244v5
author : shubham.aiengineer@gmail.com
"""

import torch
from torch import nn

class SqueezeExitationBlock(nn.Module):
    """SqueezeExitationBlock = Pooling + flatten + FC + ReLU + FC + HS"""
    def __init__(self, in_channels: int):
        """
        Args:
            in_channels (int):  Input channels.
        """
        super().__init__()
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.linear1 = nn.Linear(in_channels, in_channels // 4)  # divide by 4 is mentioned in the paper, 5.3. Large squeeze-and-excite
        self.act1 = nn.ReLU()
        self.linear2 = nn.Linear(in_channels // 4, in_channels)
        self.act2 = nn.Hardsigmoid()
 
    def forward(self, x):
        identity = x
 
        x = self.pool1(x)
        x = torch.flatten(x, 1)
        x = self.linear1(x)
        x = self.act1(x)
        x = self.linear2(x)
        x = self.act2(x)
        x = identity * x[:, :, None, None]
 
        return x
 
class ConvNormActBlock(nn.Module):
    """ConvNormActBlock = Conv + BN + Act"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: list, stride: int = 1, padding: int = 0, groups: int = 1, activation: torch.nn = nn.Hardswish):
        """
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            kernel_size (list): Size of the convolutional kernel
            stride (int, optional): Stride of the convolutional kernel. Defaults to 1.
            groups (int, optional): Number of groups for depthwise seperable convolution. Defaults to 1.
            activation (torch.nn, optional): Activation function. Defaults to nn.Hardswish.
        """
        super().__init__()
        # bias is false because we are using batch normalization, which already has bias
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = activation()
 
    def forward(self, x):
        """Perform forward pass."""
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
 
        return x
 
 
class InverseResidualBlock(nn.Module):
    """InverseResidualBlock with SEBlock"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, expansion_size: int = 6, stride: int = 1, use_se: bool = True, activation: nn.Module = nn.Hardswish):
        """
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            kernel_size (int): Size of the convolutional kernel
            expansion_size (int, optional): Size of the expansion factor. Defaults to 6.
                expansion_size = in_channels * expansion_factor(MobileNetV2)
            stride (int, optional): Stride of the convolutional kernel. Defaults to 1.
            use_se (bool, optional): Whether to add squeeze and exitation block or not. Defaults to True.
            activation (nn.Module, optional): Activation function. Defaults to nn.Hardswish.
        """
        super().__init__()
        self.residual = (in_channels == out_channels) and (stride == 1)
        self.use_se = use_se
        # PWConv
        self.pointwise_conv1 = (ConvNormActBlock(in_channels, expansion_size, (1, 1), activation=activation)
            if in_channels != expansion_size
            else nn.Identity()
        )  # If it's not the first layer, then we need to add a 1x1 convolutional layer to expand the number of channels
        # DWConv
        self.depthwise_conv = ConvNormActBlock(expansion_size, expansion_size, (kernel_size, kernel_size), stride=stride, padding=kernel_size // 2, groups=expansion_size, activation=activation)
        if self.use_se:
            self.se = SqueezeExitationBlock(expansion_size)
        # PWConv: no activation
        self.pointwise_conv2 = ConvNormActBlock(expansion_size, out_channels, (1, 1), activation=nn.Identity)
 
    def forward(self, x):
        """Perform forward pass."""
        identity = x
 
        x = self.pointwise_conv1(x)
        x = self.depthwise_conv(x)
        if self.use_se:
            x = self.se(x)
        x = self.pointwise_conv2(x)

        if self.residual:
            x = x + identity
 
        return x
 
 
class MobileNetV3(nn.Module):
    """MobileNetV3"""
    def __init__(self, n_classes: int = 1000, input_channel: int = 3, config: str = "small", dropout: float = 0.8):
        """
        Args:
        n_classes (int): Number of output neuron in last layer. Default 1000
        input_channel (int): Number of input channels in first conv layer. Default is 3.
        config (str): A string value indicating the configuration of MobileNetV3, either `large` or `small`. Default is `small`.
        dropout (float)[0, 1] : A float parameter for dropout in last layer, between 0 and 1. Default is 0.8.
        """
        super().__init__() 
        # The configuration of MobileNetv3.

        # Input channels, kernel size, expension size, output channels, use_se, activation, stride
        RE = nn.ReLU
        HS = nn.Hardswish
        configs_dict = {
            "small": (
                (16, 3, 16, 16, True, RE, 2),
                (16, 3, 72, 24, False, RE, 2),
                (24, 3, 88, 24, False, RE, 1),
                (24, 5, 96, 40, True, HS, 2),
                (40, 5, 240, 40, True, HS, 1),
                (40, 5, 240, 40, True, HS, 1),
                (40, 5, 120, 48, True, HS, 1),
                (48, 5, 144, 48, True, HS, 1),
                (48, 5, 288, 96, True, HS, 2),
                (96, 5, 576, 96, True, HS, 1),
                (96, 5, 576, 96, True, HS, 1),
            ),
            "large": (
                (16, 3, 16, 16, False, RE, 1),
                (16, 3, 64, 24, False, RE, 2),
                (24, 3, 72, 24, False, RE, 1),
                (24, 5, 72, 40, True, RE, 2),
                (40, 5, 120, 40, True, RE, 1),
                (40, 5, 120, 40, True, RE, 1),
                (40, 3, 240, 80, False, HS, 2),
                (80, 3, 200, 80, False, HS, 1),
                (80, 3, 184, 80, False, HS, 1),
                (80, 3, 184, 80, False, HS, 1),
                (80, 3, 480, 112, True, HS, 1),
                (112, 3, 672, 112, True, HS, 1),
                (112, 5, 672, 160, True, HS, 2),
                (160, 5, 960, 160, True, HS, 1),
                (160, 5, 960, 160, True, HS, 1),
            ),
        }
        # Stage 0: preprocess
        self.model = nn.Sequential(ConvNormActBlock(input_channel, 16, (3, 3), stride=2, padding=1, activation=nn.Hardswish))
 
        for (in_channels, kernel_size, expansion_size, out_channels, use_se, activation, stride) in configs_dict[config]:
            self.model.append(
                InverseResidualBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    expansion_size=expansion_size,
                    stride=stride,
                    use_se=use_se,
                    activation=activation,
                )
            )
 
        hidden_channels = 576 if config == "small" else 960
        # _out_channel = 1024 if config == "small" else 1280
        # Stage last:
        self.model.append(ConvNormActBlock(out_channels, hidden_channels, (1, 1), activation=nn.Hardswish))
 
        self.index = [16, 24, 48, 576]
        self.width_list = [i.size(1) for i in self.forward(torch.randn(1, 3, 640, 640))]
 
    def forward(self, x):
        """Perform forward pass."""
        results = [None, None, None, None]
 
        for model in self.model:
            x = model(x)
            if x.size(1) in self.index:
                position = self.index.index(x.size(1))  # Find the position in the index list
                results[position] = x
 
        return results
