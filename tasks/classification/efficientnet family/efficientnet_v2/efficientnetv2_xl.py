# Copyright 2021 Google Research. All Rights Reserved.
# TensorFlow/Keras adaptation. Licensed under the Apache License, Version 2.0.
# See LICENSE in this package.
"""Readable, standalone EfficientNetV2-XL.

Based on the architecture and default settings in:
https://github.com/google/automl/tree/master/efficientnetv2

Build a classifier: EfficientNetV2XL(classes=3, weights=None)
Build a backbone:   EfficientNetV2XL(include_top=False, weights=None)

Inputs are RGB images normalized with preprocess_input(). Weights are randomly
initialized unless a compatible local Keras weights file is supplied.
"""
import collections
import math
import os
import string

import tensorflow as tf

backend = tf.keras.backend
layers = tf.keras.layers
models = tf.keras.models
keras_utils = tf.keras.utils


# ======================================================================
# 1. Model settings
# ======================================================================

# Every row describes one stage. Repeats are the number of blocks in it.
# Fused blocks combine expansion and spatial convolution; MBConv blocks
# use a depthwise convolution and squeeze-and-excitation (SE).
BlockArgs = collections.namedtuple(
    'BlockArgs',
    ['kernel_size', 'num_repeat', 'input_filters', 'output_filters',
     'expand_ratio', 'strides', 'conv_type', 'se_ratio'],
)

DEFAULT_BLOCKS_ARGS = [
    BlockArgs(kernel_size=3, num_repeat=4, input_filters=32,
              output_filters=32, expand_ratio=1, strides=1,
              conv_type='fused', se_ratio=None),
    BlockArgs(kernel_size=3, num_repeat=8, input_filters=32,
              output_filters=64, expand_ratio=4, strides=2,
              conv_type='fused', se_ratio=None),
    BlockArgs(kernel_size=3, num_repeat=8, input_filters=64,
              output_filters=96, expand_ratio=4, strides=2,
              conv_type='fused', se_ratio=None),
    BlockArgs(kernel_size=3, num_repeat=16, input_filters=96,
              output_filters=192, expand_ratio=4, strides=2,
              conv_type='mbconv', se_ratio=0.25),
    BlockArgs(kernel_size=3, num_repeat=24, input_filters=192,
              output_filters=256, expand_ratio=6, strides=1,
              conv_type='mbconv', se_ratio=0.25),
    BlockArgs(kernel_size=3, num_repeat=32, input_filters=256,
              output_filters=512, expand_ratio=6, strides=2,
              conv_type='mbconv', se_ratio=0.25),
    BlockArgs(kernel_size=3, num_repeat=8, input_filters=512,
              output_filters=640, expand_ratio=6, strides=1,
              conv_type='mbconv', se_ratio=0.25),
]


# ======================================================================
# 2. Initializers and preprocessing
# ======================================================================

@keras_utils.register_keras_serializable(
    package='ReadableEfficientNetV2', name='OfficialConvInitializerV2XL'
)
class OfficialConvInitializer(tf.keras.initializers.Initializer):
    """Untruncated normal distribution used in the Google reference."""

    def __call__(self, shape, dtype=None):
        fan_out = int(shape[0] * shape[1] * shape[3])
        return tf.random.normal(
            shape, stddev=math.sqrt(2.0 / fan_out), dtype=dtype or tf.float32
        )

    def get_config(self):
        return {}


@keras_utils.register_keras_serializable(
    package='ReadableEfficientNetV2', name='OfficialDenseInitializerV2XL'
)
class OfficialDenseInitializer(tf.keras.initializers.Initializer):
    """Uniform distribution used for the final classification layer."""

    def __call__(self, shape, dtype=None):
        limit = 1.0 / math.sqrt(int(shape[1]))
        return tf.random.uniform(shape, -limit, limit, dtype=dtype or tf.float32)

    def get_config(self):
        return {}


def preprocess_input(images, mode='v2'):
    """Normalize RGB values in [0, 255]; resize and crop separately.

    mode='v2' uses the reference V2 evaluation normalization (x-128)/128.
    mode='legacy' uses RGB ImageNet mean/std as in the reference's optional
    EfficientNetV1-style preprocessing. Match the mode to your training setup
    and checkpoint. Neither mode performs cropping or resizing.
    """
    images = tf.cast(images, tf.float32)
    if mode == 'v2':
        return (images - 128.0) / 128.0
    if mode == 'legacy':
        mean = tf.constant([0.485 * 255, 0.456 * 255, 0.406 * 255])
        std = tf.constant([0.229 * 255, 0.224 * 255, 0.225 * 255])
        return (images - mean) / std
    raise ValueError("mode must be 'v2' or 'legacy'")


def round_filters(filters, width_coefficient, depth_divisor=8):
    """Apply the channel rounding used in Google's V2 builder."""
    filters *= width_coefficient
    return max(
        depth_divisor,
        int(filters + depth_divisor / 2) // depth_divisor * depth_divisor,
    )


def round_repeats(repeats, depth_coefficient):
    """Scale a stage's repeat count, rounding up to a whole number."""
    return int(math.ceil(repeats * depth_coefficient))






# ======================================================================
# 3. Block helpers
# ======================================================================

def SE(inputs, input_filters, expanded_filters, se_ratio, prefix):
    """Learn a channel weight using the input size before expansion."""
    se_filters = max(1, int(input_filters * se_ratio))
    se = layers.GlobalAveragePooling2D(
        data_format='channels_last', name=prefix + 'se_squeeze'
    )(inputs)
    se = layers.Reshape((1, 1, expanded_filters), name=prefix + 'se_reshape')(se)
    se = layers.Conv2D(
             se_filters,
             1,
             padding='same',
             data_format='channels_last',
             kernel_initializer=OfficialConvInitializer(),
             name=prefix + 'se_reduce',
             activation='swish',
             use_bias=True,
         )(se)
    se = layers.Conv2D(
             expanded_filters,
             1,
             padding='same',
             data_format='channels_last',
             kernel_initializer=OfficialConvInitializer(),
             name=prefix + 'se_expand',
             activation='sigmoid',
             use_bias=True,
         )(se)
    return layers.Multiply(name=prefix + 'se_excite')([inputs, se])




def mb_conv_block(inputs, block_args, drop_rate, prefix):
    """MBConv: expansion -> depthwise convolution -> SE -> projection."""
    expanded_filters = block_args.input_filters * block_args.expand_ratio
    x = inputs

    # 1. Expand channels when the expansion ratio is greater than one.
    if block_args.expand_ratio != 1:
        x = layers.Conv2D(
                expanded_filters,
                1,
                padding='same',
                data_format='channels_last',
                kernel_initializer=OfficialConvInitializer(),
                name=prefix + 'expand_conv',
                use_bias=False,
            )(x)
        x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name=prefix + 'expand_bn')(x)
        x = layers.Activation('swish', name=prefix + 'expand_activation')(x)

    # 2. Spatial depthwise convolution.
    x = layers.DepthwiseConv2D(
        block_args.kernel_size, strides=block_args.strides, padding='same',
        use_bias=False, data_format='channels_last',
        depthwise_initializer=OfficialConvInitializer(), name=prefix + 'dwconv',
    )(x)
    x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name=prefix + 'bn')(x)
    x = layers.Activation('swish', name=prefix + 'activation')(x)

    # 3. SE recalibrates the channels, if this stage uses it.
    if block_args.se_ratio is not None and 0 < block_args.se_ratio <= 1:
        x = SE(
            x, block_args.input_filters, expanded_filters, block_args.se_ratio, prefix
        )

    # 4. Project to output channels and add the residual when possible.
    x = layers.Conv2D(
            block_args.output_filters,
            1,
            padding='same',
            data_format='channels_last',
            kernel_initializer=OfficialConvInitializer(),
            name=prefix + 'project_conv',
            use_bias=False,
        )(x)
    x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name=prefix + 'project_bn')(x)
    if (
        block_args.strides == 1
        and block_args.input_filters == block_args.output_filters
    ):
        if drop_rate > 0:
            x = layers.Dropout(
                drop_rate, noise_shape=(None, 1, 1, 1), name=prefix + 'drop'
            )(x)
        x = layers.Add(name=prefix + 'add')([inputs, x])
    return x


def FusedMBConvBlock(inputs, block_args, drop_rate, prefix):
    """Fused MBConv: use a regular spatial convolution in place of depthwise."""
    x = inputs
    if block_args.expand_ratio != 1:
        # Expand and perform the spatial convolution in one step.
        filters = block_args.input_filters * block_args.expand_ratio
        x = layers.Conv2D(
                filters,
                block_args.kernel_size,
                padding='same',
                data_format='channels_last',
                kernel_initializer=OfficialConvInitializer(),
                name=prefix + 'expand_conv',
                strides=block_args.strides,
                use_bias=False,
            )(x)
        x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name=prefix + 'expand_bn')(x)
        x = layers.Activation('swish', name=prefix + 'expand_activation')(x)

        # Map expanded channels to the output channels.
        x = layers.Conv2D(
                block_args.output_filters,
                1,
                padding='same',
                data_format='channels_last',
                kernel_initializer=OfficialConvInitializer(),
                name=prefix + 'project_conv',
                use_bias=False,
            )(x)
        x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name=prefix + 'project_bn')(x)
    else:
        # With no expansion, the spatial convolution is the projection.
        x = layers.Conv2D(
                block_args.output_filters,
                block_args.kernel_size,
                padding='same',
                data_format='channels_last',
                kernel_initializer=OfficialConvInitializer(),
                name=prefix + 'project_conv',
                strides=block_args.strides,
                use_bias=False,
            )(x)
        x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name=prefix + 'project_bn')(x)
        x = layers.Activation('swish', name=prefix + 'project_activation')(x)

    if (
        block_args.strides == 1
        and block_args.input_filters == block_args.output_filters
    ):
        if drop_rate > 0:
            x = layers.Dropout(
                drop_rate, noise_shape=(None, 1, 1, 1), name=prefix + 'drop'
            )(x)
        x = layers.Add(name=prefix + 'add')([inputs, x])
    return x


# ======================================================================
# 4. Model builder
# ======================================================================

def EfficientNetV2(
    width_coefficient, depth_coefficient, default_resolution, dropout_rate,
    blocks_args, model_name='efficientnetv2', include_top=True, weights=None,
    input_tensor=None, input_shape=None, pooling=None, classes=1000,
    classifier_activation='softmax', drop_connect_rate=0.2,
):
    """Build a V2 classifier or a spatial backbone for segmentation.

    With include_top=True, return class probabilities by default. Set
    classifier_activation=None to return the reference model's logits.
    With include_top=False and pooling=None, return the final feature map.
    weights is None or a compatible local Keras weights file. No pretrained
    weights are included; original checkpoints need conversion and validation.
    """
    if weights is not None and not os.path.isfile(os.fspath(weights)):
        raise ValueError('weights must be None or a compatible local Keras weights file')
    if pooling not in (None, 'avg', 'max'):
        raise ValueError("pooling must be None, 'avg', or 'max'")
    if not 0 <= drop_connect_rate < 1:
        raise ValueError('drop_connect_rate must be in [0, 1)')
    if not isinstance(classes, int) or isinstance(classes, bool) or classes < 1:
        raise ValueError('classes must be a positive integer')
    if input_shape is None:
        input_shape = (
            (default_resolution, default_resolution, 3)
            if include_top else (None, None, 3)
        )
    if len(input_shape) != 3 or input_shape[-1] != 3:
        raise ValueError('input_shape must be channels-last (height, width, 3)')
    if any(dim is not None and (not isinstance(dim, int) or dim < 32) for dim in input_shape[:2]):
        raise ValueError('height and width must be None or integers >= 32')

    if input_tensor is None:
        img_input = layers.Input(shape=input_shape)
    elif backend.is_keras_tensor(input_tensor):
        img_input = input_tensor
    else:
        img_input = layers.Input(tensor=input_tensor, shape=input_shape)

    # Stem: the first 3x3 convolution reduces the image size by half.
    stem_filters = round_filters(blocks_args[0].input_filters, width_coefficient)
    x = layers.Conv2D(
            stem_filters,
            3,
            padding='same',
            data_format='channels_last',
            kernel_initializer=OfficialConvInitializer(),
            name='stem_conv',
            strides=2,
            use_bias=False,
        )(img_input)
    x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name='stem_bn')(x)
    x = layers.Activation('swish', name='stem_activation')(x)

    # Build each stage using its official block type, repeats, and channels.
    num_blocks_total = sum(
        round_repeats(block.num_repeat, depth_coefficient)
        for block in blocks_args
    )
    block_num = 0
    for idx, block_args in enumerate(blocks_args):
        block_args = block_args._replace(
            input_filters=round_filters(block_args.input_filters, width_coefficient),
            output_filters=round_filters(block_args.output_filters, width_coefficient),
            num_repeat=round_repeats(block_args.num_repeat, depth_coefficient),
        )
        for bidx in range(block_args.num_repeat):
            if bidx:
                block_args = block_args._replace(input_filters=block_args.output_filters, strides=1)
            if bidx >= len(string.ascii_lowercase):
                # XL stage 6 has 32 blocks. Use letters a-z, then aa, ab, ...
                suffix = string.ascii_lowercase[bidx // 26 - 1] + string.ascii_lowercase[bidx % 26]
            else:
                suffix = string.ascii_lowercase[bidx]
            prefix = 'block{}{}_'.format(idx + 1, suffix)
            drop_rate = drop_connect_rate * float(block_num) / num_blocks_total
            if block_args.conv_type == 'fused':
                x = FusedMBConvBlock(x, block_args, drop_rate, prefix)
            else:
                x = mb_conv_block(x, block_args, drop_rate, prefix)
            block_num += 1

    # Top convolution and optional classification head.
    x = layers.Conv2D(
            round_filters(1280, width_coefficient),
            1,
            padding='same',
            data_format='channels_last',
            kernel_initializer=OfficialConvInitializer(),
            name='top_conv',
            use_bias=False,
        )(x)
    x = layers.BatchNormalization(axis=-1, momentum=0.9, epsilon=1e-3, name='top_bn')(x)
    x = layers.Activation('swish', name='top_activation')(x)
    if include_top:
        x = layers.GlobalAveragePooling2D(data_format='channels_last', name='avg_pool')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name='top_dropout')(x)
        x = layers.Dense(
            classes, activation=classifier_activation,
            kernel_initializer=OfficialDenseInitializer(), name='probs',
        )(x)
    elif pooling == 'avg':
        x = layers.GlobalAveragePooling2D(data_format='channels_last', name='avg_pool')(x)
    elif pooling == 'max':
        x = layers.GlobalMaxPooling2D(data_format='channels_last', name='max_pool')(x)

    inputs = keras_utils.get_source_inputs(img_input) if input_tensor is not None else img_input
    model = models.Model(inputs, x, name=model_name)
    if weights is not None:
        model.load_weights(os.fspath(weights))
    return model




# ======================================================================
# 5. EfficientNetV2-XL configuration
# ======================================================================

def EfficientNetV2XL(
    include_top=True, weights=None, input_tensor=None, input_shape=None,
    pooling=None, classes=1000, **kwargs,
):
    """Build EfficientNetV2-XL as a classifier or backbone."""
    return EfficientNetV2(
        width_coefficient=1.0,
        depth_coefficient=1.0,
        default_resolution=512,
        dropout_rate=0.4,
        blocks_args=DEFAULT_BLOCKS_ARGS,
        model_name='efficientnetv2-xl',
        include_top=include_top,
        weights=weights,
        input_tensor=input_tensor,
        input_shape=input_shape,
        pooling=pooling,
        classes=classes,
        **kwargs,
    )


if __name__ == '__main__':
    model = EfficientNetV2XL()
    model.summary()
