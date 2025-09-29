import torch.nn as nn
import torch.nn.functional as F
 
    
class ConvNormReLUBlock(nn.Module):
    """RseNet ConvNormReLUBlock = Conv2d + BatchNorm2d + Activation"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1, activation=None):
        """
        Initialize ConvNormLayer block.
        Args:
            in_channels (int): Input channels.
            out_channels (int): Output channels.
            filter_size (int): filter size.
            stride (int): Stride.
            groups (int): Groups.
            activation (str): Activation Function.
        """
        super(ConvNormReLUBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=groups)
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = activation
 
    def forward(self, inputs):
        out = self.conv(inputs)
        out = self.bn(out)
        if self.act:
            out = getattr(F, self.act)(out)
        return out
 
 
class SqueezeExitationBlock(nn.Module):
    """SqueezeExitationBlock = """
    def __init__(self, in_channels, se_ratio=16):
        """
        Initialize SELayer block.
        Args:
            in_channels (int): Input channels.
            se_ratio (int): Reduction ratio.
        """
        super(SqueezeExitationBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // se_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // se_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )
 
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
 
 
class BasicBlock(nn.Module):
    """ResNet BasicBlock with standard convolution layers."""
    expansion = 1
    def __init__(self, in_channels, out_channels, stride, shortcut, variant='b', use_SEblock=False):
        """
        Initialize BasicBlock block.
        Args:
            in_channels (int): Input channels.
            out_channels (int): Output channels.
            stride (int): Stride.
            shortcut : Shortcut.
            variant (str): Variant.
            use_SEBlock (bool): 
        """
        super(BasicBlock, self).__init__()
        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential()
                self.short.add_sublayer('pool', nn.AvgPool2d(kernel_size=2, stride=2, padding=0, ceil_mode=True))
                self.short.add_sublayer('conv', ConvNormReLUBlock(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1))
            else:
                self.short = ConvNormReLUBlock(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride)
 
        self.branch2a = ConvNormReLUBlock(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=stride, activation='relu')
 
        self.branch2b = ConvNormReLUBlock(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, activation=None)
 
        self.use_SEblock = use_SEblock
        if self.use_SEblock:
            self.se = SqueezeExitationBlock(out_channels)
 
    def forward(self, inputs):
        out = self.branch2a(inputs)
        out = self.branch2b(out)
 
        if self.use_SEblock:
            out = self.se(out)
 
        if self.shortcut:
            short = inputs
        else:
            short = self.short(inputs)
 
        out = out + short
        out = F.relu(out)
 
        return out
 
 
class BottleNeck(nn.Module):
    expansion = 4
 
    def __init__(self, in_channels, out_channels, stride, shortcut, activation='relu', variant='d', use_SEblock=False):
        """
        Initialize BottleNeck block.
        Args:
            in_channels (int): Input channels.
            out_channels (int): Output channels.
            stride (int): Stride.
            shortcut : Shortcut.
            activation (str): Activation Function.
            variant (str): Variant.
            use_SEblock (bool): 
        """
        super().__init__()
 
        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride
 
        width = out_channels
 
        self.branch2a = ConvNormReLUBlock(in_channels, width, 1, stride1, activation=activation)
        self.branch2b = ConvNormReLUBlock(width, width, 3, stride2, activation=activation)
        self.branch2c = ConvNormReLUBlock(width, out_channels * self.expansion, 1, 1)
 
        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential()
                self.short.add_sublayer('pool', nn.AvgPool2d(kernel_size=2, stride=2, padding=0, ceil_mode=True))
                self.short.add_sublayer('conv', ConvNormReLUBlock(in_channels=in_channels, out_channels=out_channels * self.expansion, kernel_size=1, stride=1))
            else:
                self.short = ConvNormReLUBlock(in_channels, out_channels * self.expansion, 1, stride)
 
        self.use_SEblock = use_SEblock
        if self.use_SEblock:
            self.se = SqueezeExitationBlock(out_channels * 4)
 
    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)
 
        if self.use_SEblock:
            out = self.se(out)
 
        if self.shortcut:
            short = x
        else:
            short = self.short(x)
 
        out = out + short
        out = F.relu(out)
 
        return out
 
 
class Blocks(nn.Module):
    def __init__(self, in_channels, out_channels, repeats, block, stage_num, use_SEblock=False, variant='b'):
        """
        Initialize repeat Blocks block.
        Args:
            in_channels (int): Input channels.
            out_channels (int): Output channels.
            repeats (int): Repeat times.
            block : Repeat blocks.
            stage_num : Stage number.
            use_SEblock (bool): 
            variant (str): Variant.            
        """
        super(Blocks, self).__init__()
        self.blocks = nn.ModuleList()
        block = globals()[block]
        for i in range(repeats):
            self.blocks.append(
                block(in_channels, out_channels,
                    stride=2 if ((i == 0) and (stage_num != 2)) else 1,
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    use_SEblock=use_SEblock)
            )
            if i == 0:
                in_channels = out_channels * block.expansion
 
    def forward(self, inputs):
        block_out = inputs
        for block in self.blocks:
            block_out = block(block_out)
        return block_out