#source: https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch
import os
import sys

# Add the project root directory to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, project_root)

from masterface.models._backbones import get_model
import numpy as np
import torch
from masterface.models.base import BaseFaceMapper
import torch.nn as nn
import torch.nn.functional as F

class L2NormWrapper(nn.Module):
    """Wraps a model to L2 normalize its output."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x = self.model(x)
        return F.normalize(x, p=2, dim=1)

class ArcfaceR100FromInsightface(BaseFaceMapper):
    
    @classmethod
    def get_name(cls):
        return 'arcface_r100_from_insightface'
    
    @classmethod
    def get_input_size(cls):
        return 112
    
    @classmethod
    def get_model(cls, device='cpu'):
        from masterface.models._weight_fetch import ensure_weights
        ensure_weights('arcface')
        MODELS_WEIGHTS_DIR = os.path.join('data', 'weights', 'arcface', 'backbone.pth')

        net = get_model('r100', fp16=False)
        net.load_state_dict(torch.load(MODELS_WEIGHTS_DIR, map_location='cpu'))
        net.eval()
        #add L2 normalization layer
        net = L2NormWrapper(net)
        return net
    
    @classmethod
    def perform_preprocessing(cls, imgs):
        return (np.float32(imgs) - 127.5) / 127.5
    
    @classmethod
    def undo_preprocessing(cls, imgs):
        return (np.float32(imgs) * 127.5) + 127.5
    
    @classmethod
    def get_model_output_range(cls):
        return (-1.0, 1.0)


if __name__ == '__main__':
    model = ArcfaceR100FromInsightface.get_model()
    model.summary()
