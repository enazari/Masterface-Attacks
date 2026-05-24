"""
Distance functions for comparing face embeddings.
"""
import math
import numpy as np

class DistanceFunctions:
    """Collection of distance functions for comparing face embeddings."""
    
    @staticmethod
    def euclidean(a, b):
        """Calculate Euclidean distance between vectors."""
        return np.linalg.norm(a-b)

    @staticmethod
    def cosine(a, b):
        """Calculate cosine distance between vectors."""
        return 1 - np.sum(a*b)/(np.linalg.norm(a) * np.linalg.norm(b))

    @staticmethod
    def arc_cosine(a, b):
        """
        Calculate angular distance based on cosine similarity.
        
        This is obtained from https://github.com/davidsandberg/facenet/blob/096ed770f163957c1e56efa7feeb194773920f6e/src/facenet.py#L101
        """
        dot = np.sum(np.multiply(a, b))
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        similarity = dot / norm
        return np.arccos(similarity) / math.pi

    @staticmethod
    def get_distance_function(distance_func_name):
        """Get the distance function by name."""
        if distance_func_name == 'euclidean':
            return DistanceFunctions.euclidean
        elif distance_func_name == 'cosine':
            return DistanceFunctions.cosine
        elif distance_func_name == 'arc_cosine':
            return DistanceFunctions.arc_cosine
        else:
            raise ValueError("distance_func must be 'euclidean', 'cosine', or 'arc_cosine'") 