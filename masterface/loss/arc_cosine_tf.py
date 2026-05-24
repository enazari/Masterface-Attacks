import tensorflow as tf

def loss(y_true, y_pred):
    """
    Calculates the angular distance (arc cosine) between two tensors using TensorFlow.

    Angular Distance = arccos(Cosine Similarity)
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Normalize the vectors
    y_true_normalized = tf.linalg.normalize(y_true, axis=-1)[0]
    y_pred_normalized = tf.linalg.normalize(y_pred, axis=-1)[0]

    # Calculate cosine similarity
    cosine_similarity = tf.reduce_sum(tf.multiply(y_true_normalized, y_pred_normalized), axis=-1)

    # Clamp the similarity to the valid range [-1, 1] for acos
    cosine_similarity_clamped = tf.clip_by_value(cosine_similarity, -1.0, 1.0)

    # Calculate arc cosine distance (angle in radians)
    angle = tf.math.acos(cosine_similarity_clamped)


    return angle 