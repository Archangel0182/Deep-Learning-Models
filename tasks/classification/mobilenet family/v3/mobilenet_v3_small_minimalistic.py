"""MobileNetV3Small Minimalistic, using TensorFlow's official Keras implementation.

The reference research/slim code defines these reduced-complexity V3 models.
This adapter delegates the network to tf_keras.applications. The architecture
source is in TensorFlow/Keras; it is not reproduced in this file.
"""
import os
import tf_keras


def MobileNetV3SmallMinimalistic(
    input_shape=(224, 224, 3),
    alpha=1.0,
    include_top=True,
    weights=None,
    pooling=None,
    classes=1000,
    classifier_activation='softmax',
):
    """Build the MobileNetV3Small minimalistic classification model.

    alpha changes network width. weights is None or a compatible local Keras
    weights file. The model expects externally preprocessed RGB input, as
    include_preprocessing is disabled. None activation returns logits.
    """
    if weights is not None and not os.path.isfile(os.fspath(weights)):
        raise ValueError('weights must be None or a compatible local Keras weights file')
    return tf_keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        alpha=alpha,
        minimalistic=True,
        include_top=include_top,
        weights=weights,
        pooling=pooling,
        classes=classes,
        classifier_activation=classifier_activation,
        include_preprocessing=False,
    )


if __name__ == '__main__':
    model = MobileNetV3SmallMinimalistic(weights=None)
    model.summary()
