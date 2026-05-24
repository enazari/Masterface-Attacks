"""
Evaluation metrics for face recognition systems.
"""

class EvaluationMetrics:
    """Provides methods for calculating model evaluation metrics."""
    
    @staticmethod
    def accuracy(tp, fp, tn, fn):
        """Calculate accuracy from confusion matrix values."""
        return (tp + tn) / (tp + fp + tn + fn)
    
    
    @staticmethod
    def false_acceptance_rate(tp, fp, tn, fn):
        """Calculate false acceptance rate (FAR) from confusion matrix values."""
        return fp / (fp + tn) if (fp + tn) != 0 else 0
    
    # @staticmethod
    # def false_acceptance_rate(tp, fp, tn, fn):
    #     """Calculate false acceptance rate (FAR) from confusion matrix values (obsolete)."""
    #     return fp / (tp + fp + tn + fn)
    
    @staticmethod
    def false_rejection_rate(tp, fp, tn, fn):
        """Calculate false rejection rate (FRR) from confusion matrix values."""
        return fn / (tp + fn) if (tp + fn) != 0 else 0 