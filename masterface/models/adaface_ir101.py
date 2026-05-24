"""
AdaFace IR101 face recognition model from CVLface.
Architecture ported from CVLface's models/iresnet/model.py
Source: foreign-repositories/CVLface/cvlface/research/recognition/code/run_v1/models/iresnet/model.py
"""

import os
import sys
from collections import namedtuple

# Add the project root directory to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
from torch.nn import Conv2d, Linear
from torch.nn import BatchNorm1d, BatchNorm2d
from torch.nn import ReLU, Sigmoid, PReLU
from torch.nn import Module, Sequential
from torch.nn import Dropout, MaxPool2d
import torch.nn.functional as F
import numpy as np

from masterface.models.base import BaseFaceMapper


# ==================== Architecture Components (from CVLface) ====================

def initialize_weights(modules):
    """Initialize weights for Conv2d, BatchNorm2d, and Linear layers."""
    for m in modules:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight,
                                    mode='fan_out',
                                    nonlinearity='relu')
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight,
                                    mode='fan_out',
                                    nonlinearity='relu')
            if m.bias is not None:
                m.bias.data.zero_()


class Flatten(Module):
    """Flatten layer."""
    def forward(self, input):
        # Use reshape instead of view to handle non-contiguous tensors
        return input.reshape(input.size(0), -1)


class LinearBlock(Module):
    """Linear block with Conv2d and BatchNorm2d."""
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups=1):
        super(LinearBlock, self).__init__()
        self.conv = Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False)
        self.bn = BatchNorm2d(out_c)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class SEModule(Module):
    """Squeeze-and-Excitation module."""
    def __init__(self, channels, reduction):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = Conv2d(channels, channels // reduction,
                          kernel_size=1, padding=0, bias=False)
        nn.init.xavier_uniform_(self.fc1.weight.data)
        self.relu = ReLU(inplace=True)
        self.fc2 = Conv2d(channels // reduction, channels,
                          kernel_size=1, padding=0, bias=False)
        self.sigmoid = Sigmoid()

    def forward(self, x):
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return module_input * x


class BasicBlockIR(Module):
    """Basic Residual Block for IR networks."""
    def __init__(self, in_channel, depth, stride):
        super(BasicBlockIR, self).__init__()
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth))
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth))

    def forward(self, x):
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)
        return res + shortcut


class BottleneckIR(Module):
    """Bottleneck Residual Block for IR networks."""
    def __init__(self, in_channel, depth, stride):
        super(BottleneckIR, self).__init__()
        reduction_channel = depth // 4
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth))
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, reduction_channel, (1, 1), (1, 1), 0, bias=False),
            BatchNorm2d(reduction_channel),
            PReLU(reduction_channel),
            Conv2d(reduction_channel, reduction_channel, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(reduction_channel),
            PReLU(reduction_channel),
            Conv2d(reduction_channel, depth, (1, 1), stride, 0, bias=False),
            BatchNorm2d(depth))

    def forward(self, x):
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)
        return res + shortcut


class BasicBlockIRSE(BasicBlockIR):
    """Basic Residual Block with Squeeze-and-Excitation."""
    def __init__(self, in_channel, depth, stride):
        super(BasicBlockIRSE, self).__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


class BottleneckIRSE(BottleneckIR):
    """Bottleneck Residual Block with Squeeze-and-Excitation."""
    def __init__(self, in_channel, depth, stride):
        super(BottleneckIRSE, self).__init__(in_channel, depth, stride)
        self.res_layer.add_module("se_block", SEModule(depth, 16))


class Bottleneck(namedtuple('Block', ['in_channel', 'depth', 'stride'])):
    """Bottleneck configuration."""
    pass


def get_block(in_channel, depth, num_units, stride=2):
    """Create a block with num_units bottleneck layers."""
    return [Bottleneck(in_channel, depth, stride)] + \
           [Bottleneck(depth, depth, 1) for i in range(num_units - 1)]


def get_blocks(num_layers):
    """Get block configuration for different network depths."""
    if num_layers == 18:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=2),
            get_block(in_channel=64, depth=128, num_units=2),
            get_block(in_channel=128, depth=256, num_units=2),
            get_block(in_channel=256, depth=512, num_units=2)
        ]
    elif num_layers == 34:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=6),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    elif num_layers == 50:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=14),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    elif num_layers == 100:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=13),
            get_block(in_channel=128, depth=256, num_units=30),
            get_block(in_channel=256, depth=512, num_units=3)
        ]
    elif num_layers == 152:
        blocks = [
            get_block(in_channel=64, depth=256, num_units=3),
            get_block(in_channel=256, depth=512, num_units=8),
            get_block(in_channel=512, depth=1024, num_units=36),
            get_block(in_channel=1024, depth=2048, num_units=3)
        ]
    elif num_layers == 200:
        blocks = [
            get_block(in_channel=64, depth=256, num_units=3),
            get_block(in_channel=256, depth=512, num_units=24),
            get_block(in_channel=512, depth=1024, num_units=36),
            get_block(in_channel=1024, depth=2048, num_units=3)
        ]
    else:
        raise ValueError(f"Unsupported num_layers: {num_layers}")
    
    return blocks


class Backbone(Module):
    """
    IResNet Backbone from CVLface.
    Supports IR18, IR34, IR50, IR100 (IR101), IR152, IR200.
    """
    
    def __init__(self, input_size, num_layers, mode='ir', flip=False, output_dim=512):
        super(Backbone, self).__init__()
        assert input_size[0] in [112, 224], \
            "input_size should be [112, 112] or [224, 224]"
        assert num_layers in [18, 34, 50, 100, 152, 200], \
            "num_layers should be 18, 34, 50, 100, 152, or 200"
        assert mode in ['ir', 'ir_se'], \
            "mode should be ir or ir_se"
        
        self.input_layer = Sequential(Conv2d(3, 64, (3, 3), 1, 1, bias=False),
                                      BatchNorm2d(64), PReLU(64))
        blocks = get_blocks(num_layers)
        
        if num_layers <= 100:
            if mode == 'ir':
                unit_module = BasicBlockIR
            elif mode == 'ir_se':
                unit_module = BasicBlockIRSE
            output_channel = 512
        else:
            if mode == 'ir':
                unit_module = BottleneckIR
            elif mode == 'ir_se':
                unit_module = BottleneckIRSE
            output_channel = 2048

        if input_size[0] == 112:
            self.output_layer = Sequential(BatchNorm2d(output_channel),
                                           Dropout(0.4), Flatten(),
                                           Linear(output_channel * 7 * 7, output_dim),
                                           BatchNorm1d(output_dim, affine=False))
        else:
            self.output_layer = Sequential(
                BatchNorm2d(output_channel), Dropout(0.4), Flatten(),
                Linear(output_channel * 14 * 14, output_dim),
                BatchNorm1d(output_dim, affine=False))

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(
                    unit_module(bottleneck.in_channel, bottleneck.depth,
                                bottleneck.stride))
        self.body = Sequential(*modules)

        initialize_weights(self.modules())

        self.flip = flip

    def forward(self, x):
        if self.flip:
            x = x.flip(1)  # color channel flip
        
        x = self.input_layer(x)
        for idx, module in enumerate(self.body):
            x = module(x)
        
        x = self.output_layer(x)
        return x


class L2NormWrapper(nn.Module):
    """Wraps a model to L2 normalize its output."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x = self.model(x)
        return F.normalize(x, p=2, dim=1)


# ==================== Face Mapper ====================

class AdafaceIr101Webface12mFromCvlface(BaseFaceMapper):
    """
    AdaFace IR101 model trained on WebFace12M dataset from CVLface.
    
    Architecture: IR101 (IResNet-100)
    Training: WebFace12M with AdaFace loss
    Performance: LFW 99.82%, CFPFP 99.24%, IJBB@0.01 96.46%, IJBC@0.01 97.72%
    Input: 112x112 RGB images, normalized to [-1, 1]
    Output: 512-dimensional L2-normalized embeddings
    """
    
    @classmethod
    def get_name(cls):
        return 'adaface_ir101_webface12m_from_cvlface'
    
    @classmethod
    def get_input_size(cls):
        return 112
    
    @classmethod
    def get_model(cls, device='cpu'):
        """
        Load CVLface AdaFace IR101 model with pretrained weights.
        
        Returns:
            torch.nn.Module: L2-normalized IR101 model
        """
        from safetensors.torch import load_file
        from masterface.models._weight_fetch import ensure_weights

        ensure_weights('adaface_ir101')
        weights_path = os.path.join('data', 'weights', 'adaface_ir101', 'model.safetensors')

        net = Backbone(input_size=(112, 112), num_layers=100,
                      mode='ir', flip=False, output_dim=512)

        print(f"Loading CVLface AdaFace IR101 weights from: {weights_path}")
        checkpoint = load_file(weights_path, device='cpu')

        # HuggingFace safetensors wraps the backbone twice: keys are 'model.net.<bare>'.
        checkpoint = {k.removeprefix('model.net.'): v for k, v in checkpoint.items()}

        net.load_state_dict(checkpoint)
        
        net.eval()
        
        # Add L2 normalization wrapper
        net = L2NormWrapper(net)
        
        print("CVLface AdaFace IR101 model loaded successfully")
        return net
    
    @classmethod
    def perform_preprocessing(cls, imgs):
        """
        Preprocess images for CVLface AdaFace model.
        CVLface preprocessing: (img - 127.5) / 127.5
        Equivalent to: ToTensor() + Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        
        Args:
            imgs: Raw RGB images in range [0, 255]
        
        Returns:
            Normalized images in range [-1, 1]
        """
        return (np.float32(imgs) - 127.5) / 127.5
    
    @classmethod
    def undo_preprocessing(cls, imgs):
        """
        Convert normalized images back to original format.
        
        Args:
            imgs: Normalized images in range [-1, 1]
        
        Returns:
            Images in range [0, 255]
        """
        return (np.float32(imgs) * 127.5) + 127.5
    
    @classmethod
    def get_model_output_range(cls):
        """Return the valid output range for the model."""
        return (-1.0, 1.0)


if __name__ == '__main__':
    # Test model loading
    print("Testing CVLface AdaFace IR101 model...")
    model = AdafaceIr101Webface12mFromCvlface.get_model()
    
    # Test forward pass
    test_input = torch.randn(2, 3, 112, 112) * 2 - 1  # Random input in [-1, 1]
    with torch.no_grad():
        output = model(test_input)
    
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output L2 norms: {torch.norm(output, p=2, dim=1)}")
    print("Model test successful!")

