import torch
from torch import nn

class DepthwiseSepConvBlock(nn.Module):
    """DepthwiseSepConv = Depthwise + Pointwise"""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, use_relu6: bool = True):
        """
        Args:
            in_channels (int): Input channels for depthwise convolution.
            out_channels (int): Output channels for pointwise convolution.
            stride (int, optional): Stride paramemeter for depthwise convolution.
            use_relu6 (bool, optional): Whether to use standard ReLU or ReLU6 for depthwise separable convolution block.
        """
        super().__init__()
        """Depthwise conv = in_channels 3x3 conv + BN + ReLU/ReLU6"""
        """Notice: groups = in_channels"""
        self.depthwise_conv = nn.Conv2d(in_channels, in_channels, (3, 3), stride=stride, padding=1, groups=in_channels)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU6() if use_relu6 else nn.ReLU()
        """Pointwise conv = out_channels 1x1 conv + BN + ReLU/ReLU6"""
        self.pointwise_conv = nn.Conv2d(in_channels, out_channels, (1, 1))
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU6() if use_relu6 else nn.ReLU()
    def forward(self, x):
        x = self.depthwise_conv(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pointwise_conv(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x
    
class MobileNetV1(nn.Module):
    """MobileNetV1"""
    def __init__(self, input_channel: int = 3, depth_multiplier: float = 1.0, use_relu6: bool = True):
        """
        Args:
            n_classes (int, optional): Number of output neuron in last layer. Defaults to 1000.
            input_channel (int, optional): Input channels in first conv layer. Defaults to 3.
            depth_multiplier (float, optional): Network width multiplier ( width scaling ). Suggested Values - 0.25, 0.5, 0.75, 1.. Defaults to 1.0.
            use_relu6 (bool, optional): Whether to use standard ReLU or ReLU6 for depthwise separable convolution block. Defaults to True.
        """
        super().__init__()
        # The configuration of MobileNetV1
        # Input channels, Output channels, Stride
        config = (
            (32, 64, 1),    # Stage 1
            (64, 128, 2),   # Stage 2
            (128, 128, 1),  # Stage 3
            (128, 256, 2),  # Stage 3
            (256, 256, 1),  # Stage 4
            (256, 512, 2),  # Stage 4
            (512, 512, 1),  # Stage 5
            (512, 512, 1),
            (512, 512, 1),
            (512, 512, 1),
            (512, 512, 1),
            (512, 1024, 2), # Stage 6
            (1024, 1024, 1),# Stage 6
        )
        # Stage 0
        self.model = nn.Sequential(nn.Conv2d(input_channel, int(32 * depth_multiplier), (3, 3), stride=2, padding=1))
        # Adding depthwise block in the model from the config
        for in_channels, out_channels, stride in config:
            self.model.append(
                DepthwiseSepConvBlock(int(in_channels * depth_multiplier), int(out_channels * depth_multiplier), stride, use_relu6=use_relu6)
            )
        self.index = [128, 256, 512, 1024]
        self.width_list = [i.size(1) for i in self.forward(torch.randn(1, 3, 640, 640))]
    def forward(self, x):
        results = [None, None, None, None]
        for model in self.model:
            x = model(x)
            if x.size(1) in self.index:
                position = self.index.index(x.size(1))  # Find the position in the index list
                results[position] = x
        return results