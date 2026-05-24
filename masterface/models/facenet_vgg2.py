#trained on VGGFace2 Dataset 20180402-114759 :  https://github.com/davidsandberg/facenet
#trained on CASIA-WebFace 20180408-102900	
from keras_facenet import FaceNet
import numpy as np
from masterface.models.base import BaseFaceMapper

class FacenetTrainedOnVggface2(BaseFaceMapper):
    """
    Facenet model trained on VGGFace2 Dataset (20180402-114759).
    Source: https://github.com/davidsandberg/facenet
    """
    
    @classmethod
    def get_name(cls):
        return 'facenet_trained_on_vggface2'
    
    @classmethod
    def get_input_size(cls):
        return 160
    
    @classmethod
    def get_model(cls, device='cpu'):
        embedder = FaceNet(key='20180402-114759')
        return embedder.model
    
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
    model = FacenetTrainedOnVggface2.get_model()
    model.summary()
