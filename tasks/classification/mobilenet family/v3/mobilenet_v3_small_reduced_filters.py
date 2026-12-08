"""MobileNetV3SmallReducedFilters classifier using TensorFlow's official Model Garden backbone.

This file is a readable adapter: the backbone layers and block definitions live
in the installed tf-models-official package, not in this file. The classification
head below follows Model Garden's pooling and Dense-head design.

Reference:
https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py
"""
import os

import tf_keras
from official.vision.modeling.backbones import mobilenet


def MobileNetV3SmallReducedFilters(
    input_shape=(224, 224, 3),
    alpha=1.0,
    include_top=True,
    weights=None,
    pooling=None,
    classes=1000,
    classifier_activation='softmax',
    dropout_rate=0.0,
):
    """Build MobileNetV3SmallReducedFilters for image classification or feature extraction.

    Args:
        input_shape: Channels-last image shape (height, width, 3).
        alpha: Width multiplier. 1.0 uses the reference default.
        include_top: Include the classification layer if True.
        weights: None or a compatible local Keras weights file.
        pooling: With include_top=False: None, 'avg', or 'max'.
        classes: Number of class outputs when include_top=True.
        classifier_activation: 'softmax' by default; None returns logits.
        dropout_rate: Dropout before the classifier, in [0, 1).

    Returns:
        A tf_keras Model. With include_top=False, the last Model Garden
        endpoint is returned. For architectures that internally pool, that
        endpoint can be 1 x 1 rather than a spatial feature map.
    """
    if alpha <= 0:
        raise ValueError('alpha must be greater than zero')
    if not isinstance(classes, int) or isinstance(classes, bool) or classes < 1:
        raise ValueError('classes must be a positive integer')
    if not 0 <= dropout_rate < 1:
        raise ValueError('dropout_rate must be in [0, 1)')
    if pooling not in (None, 'avg', 'max'):
        raise ValueError("pooling must be None, 'avg', or 'max'")
    if weights is not None and not os.path.isfile(os.fspath(weights)):
        raise ValueError('weights must be None or a compatible local Keras weights file')
    if len(input_shape) != 3 or input_shape[-1] != 3:
        raise ValueError('input_shape must be channels-last (height, width, 3)')
    if any(size is not None and (not isinstance(size, int) or size < 32)
           for size in input_shape[:2]):
        raise ValueError('height and width must be None or integers >= 32')

    # 1. Build the official backbone with the selected width multiplier.
    input_specs = tf_keras.layers.InputSpec(shape=(None,) + tuple(input_shape))
    backbone = mobilenet.MobileNet(
        model_id='MobileNetV3SmallReducedFilters',
        filter_size_scale=alpha,
        input_specs=input_specs,
    )

    # 2. Model Garden provides a dictionary of intermediate outputs.
    # Its classification model selects the endpoint with the highest key.
    inputs = tf_keras.Input(shape=input_shape, name='input_image')
    endpoints = backbone(inputs)
    x = endpoints[max(endpoints.keys())]

    # 3. Add the classification head, or leave a feature output.
    if include_top:
        if len(x.shape) == 4:
            x = tf_keras.layers.GlobalAveragePooling2D(name='avg_pool')(x)
        elif len(x.shape) == 3:
            x = tf_keras.layers.GlobalAveragePooling1D(name='avg_pool')(x)
        x = tf_keras.layers.Dropout(dropout_rate, name='head_dropout')(x)
        x = tf_keras.layers.Dense(
            classes, activation=classifier_activation,
            kernel_initializer='random_uniform', name='predictions',
        )(x)
    elif pooling == 'avg':
        x = tf_keras.layers.GlobalAveragePooling2D(name='avg_pool')(x)
    elif pooling == 'max':
        x = tf_keras.layers.GlobalMaxPooling2D(name='max_pool')(x)

    model = tf_keras.Model(inputs, x, name='mobilenet_v3_small_reduced_filters')
    if weights is not None:
        model.load_weights(os.fspath(weights))
    return model


if __name__ == '__main__':
    model = MobileNetV3SmallReducedFilters(weights=None)
    model.summary()
