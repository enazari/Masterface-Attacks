import tensorflow as tf

cosine_loss = tf.keras.losses.CosineSimilarity(axis=-1)

def loss(y_true, y_pred):
    return cosine_loss(y_pred, y_true)
