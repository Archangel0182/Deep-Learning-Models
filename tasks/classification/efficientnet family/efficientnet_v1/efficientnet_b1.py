# Copyright 2019 The TensorFlow Authors, Pavel Yakubovskiy, Björn Barz.
# Keras adaptation. Licensed under the Apache License, Version 2.0.
# See the included LICENSE file.
"""Standalone EfficientNet-B1 classification model and U-Net backbone.

Architecture: https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet
Layer and function names: https://github.com/qubvel/efficientnet/blob/master/efficientnet/model.py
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
# 1. Block settings
# ======================================================================

BlockArgs = collections.namedtuple('BlockArgs', [
    'kernel_size', 'num_repeat', 'input_filters', 'output_filters',
    'expand_ratio', 'id_skip', 'strides', 'se_ratio',
])
BlockArgs.__new__.__defaults__ = (None,) * len(BlockArgs._fields)
# The seven B0 stages. The model builder scales their width and depth.
DEFAULT_BLOCKS_ARGS = [
    BlockArgs(kernel_size=3, num_repeat=1, input_filters=32, output_filters=16,
              expand_ratio=1, id_skip=True, strides=(1, 1), se_ratio=0.25),
    BlockArgs(kernel_size=3, num_repeat=2, input_filters=16, output_filters=24,
              expand_ratio=6, id_skip=True, strides=(2, 2), se_ratio=0.25),
    BlockArgs(kernel_size=5, num_repeat=2, input_filters=24, output_filters=40,
              expand_ratio=6, id_skip=True, strides=(2, 2), se_ratio=0.25),
    BlockArgs(kernel_size=3, num_repeat=3, input_filters=40, output_filters=80,
              expand_ratio=6, id_skip=True, strides=(2, 2), se_ratio=0.25),
    BlockArgs(kernel_size=5, num_repeat=3, input_filters=80, output_filters=112,
              expand_ratio=6, id_skip=True, strides=(1, 1), se_ratio=0.25),
    BlockArgs(kernel_size=5, num_repeat=4, input_filters=112, output_filters=192,
              expand_ratio=6, id_skip=True, strides=(2, 2), se_ratio=0.25),
    BlockArgs(kernel_size=3, num_repeat=1, input_filters=192, output_filters=320,
              expand_ratio=6, id_skip=True, strides=(1, 1), se_ratio=0.25),
]



# ======================================================================
# 2. Official weight initializers
# ======================================================================

@keras_utils.register_keras_serializable(
    package='OfficialEfficientNetPort', name='OfficialConvInitializerV1B1'
)
class OfficialConvInitializer(tf.keras.initializers.Initializer):
    """Official untruncated normal, including the depthwise fan-out rule."""
    def __call__(self, shape, dtype=None):
        fan_out = int(shape[0] * shape[1] * shape[3])
        return tf.random.normal(shape, stddev=math.sqrt(2.0 / fan_out),
                                dtype=dtype or tf.float32)

    def get_config(self):
        return {}


@keras_utils.register_keras_serializable(
    package='OfficialEfficientNetPort', name='OfficialDenseInitializerV1B1'
)
class OfficialDenseInitializer(tf.keras.initializers.Initializer):
    def __call__(self, shape, dtype=None):
        limit = 1.0 / math.sqrt(int(shape[1]))
        return tf.random.uniform(shape, -limit, limit, dtype=dtype or tf.float32)

    def get_config(self):
        return {}


CONV_KERNEL_INITIALIZER = OfficialConvInitializer
DENSE_KERNEL_INITIALIZER = OfficialDenseInitializer



# ======================================================================
# 3. Preprocessing and scaling helpers
# ======================================================================

def preprocess_input(x, **kwargs):
    """Normalize RGB tensors in [0, 255] using the standard ImageNet values.

    Apply after resizing/cropping; never apply twice. Not AdvProp preprocessing.
    """
    if kwargs:
        raise TypeError('Unsupported preprocess_input keyword arguments: ' + ', '.join(kwargs))
    x = tf.cast(x, tf.float32)
    return (x - tf.constant([0.485 * 255, 0.456 * 255, 0.406 * 255])) / tf.constant(
        [0.229 * 255, 0.224 * 255, 0.225 * 255])


def get_swish(**kwargs):
    return tf.nn.swish


def get_dropout(**kwargs):
    return layers.Dropout


def round_filters(filters, width_coefficient, depth_divisor):
    """Scale channels and round them to the configured divisor."""
    filters *= width_coefficient
    new_filters = max(
        depth_divisor,
        int(filters + depth_divisor / 2) // depth_divisor * depth_divisor,
    )
    if new_filters < 0.9 * filters:
        new_filters += depth_divisor
    return int(new_filters)


def round_repeats(repeats, depth_coefficient):
    """Scale the number of blocks in a stage, rounding upward."""
    return int(math.ceil(depth_coefficient * repeats))





# ======================================================================
# 4. MBConv block
# ======================================================================

def mb_conv_block(inputs, block_args, activation, drop_rate=None, prefix=''):
    """Build one mobile inverted bottleneck (MBConv) block.

    The block expands the channels, applies depthwise convolution and
    squeeze-and-excitation, then projects to the output channel count.
    A residual connection is added when the input and output shapes match.
    """
    bn_axis = 3
    filters = block_args.input_filters * block_args.expand_ratio

    # 1. Expansion: increase the number of channels when needed.
    if block_args.expand_ratio != 1:
        x = layers.Conv2D(
            filters,
            1,
            padding='same',
            use_bias=False,
            data_format='channels_last',
            kernel_initializer=CONV_KERNEL_INITIALIZER(),
            name=prefix + 'expand_conv',
        )(inputs)
        x = layers.BatchNormalization(
            axis=bn_axis,
            momentum=0.99,
            epsilon=1e-3,
            name=prefix + 'expand_bn',
        )(x)
        x = layers.Activation(activation, name=prefix + 'expand_activation')(x)
    else:
        x = inputs

    # 2. Depthwise convolution: process spatial features within each channel.
    x = layers.DepthwiseConv2D(
        block_args.kernel_size,
        strides=block_args.strides,
        padding='same',
        use_bias=False,
        data_format='channels_last',
        depthwise_initializer=CONV_KERNEL_INITIALIZER(),
        name=prefix + 'dwconv',
    )(x)
    x = layers.BatchNormalization(
        axis=bn_axis, momentum=0.99, epsilon=1e-3, name=prefix + 'bn'
    )(x)
    x = layers.Activation(activation, name=prefix + 'activation')(x)

    # 3. Squeeze-and-excitation: learn a weight for each expanded channel.
    has_se = block_args.se_ratio is not None and 0 < block_args.se_ratio <= 1
    if has_se:
        num_reduced_filters = max(
            1, int(block_args.input_filters * block_args.se_ratio)
        )
        se_tensor = layers.GlobalAveragePooling2D(
            data_format='channels_last', name=prefix + 'se_squeeze'
        )(x)
        se_tensor = layers.Reshape(
            (1, 1, filters), name=prefix + 'se_reshape'
        )(se_tensor)
        se_tensor = layers.Conv2D(
            num_reduced_filters,
            1,
            activation=activation,
            padding='same',
            use_bias=True,
            data_format='channels_last',
            kernel_initializer=CONV_KERNEL_INITIALIZER(),
            name=prefix + 'se_reduce',
        )(se_tensor)
        se_tensor = layers.Conv2D(
            filters,
            1,
            activation='sigmoid',
            padding='same',
            use_bias=True,
            data_format='channels_last',
            kernel_initializer=CONV_KERNEL_INITIALIZER(),
            name=prefix + 'se_expand',
        )(se_tensor)
        x = layers.multiply([x, se_tensor], name=prefix + 'se_excite')

    # 4. Projection: map the expanded channels to the block's output size.
    x = layers.Conv2D(
        block_args.output_filters,
        1,
        padding='same',
        use_bias=False,
        data_format='channels_last',
        kernel_initializer=CONV_KERNEL_INITIALIZER(),
        name=prefix + 'project_conv',
    )(x)
    x = layers.BatchNormalization(
        axis=bn_axis, momentum=0.99, epsilon=1e-3, name=prefix + 'project_bn'
    )(x)

    # 5. Residual connection: only possible when stride and channels match.
    if (
        block_args.id_skip
        and all(s == 1 for s in block_args.strides)
        and block_args.input_filters == block_args.output_filters
    ):
        if drop_rate and drop_rate > 0:
            x = get_dropout()(
                drop_rate,
                noise_shape=(None, 1, 1, 1),
                name=prefix + 'drop',
            )(x)
        x = layers.add([x, inputs], name=prefix + 'add')
    return x



# ======================================================================
# 5. EfficientNet model builder
# ======================================================================

def EfficientNet(
    width_coefficient,
    depth_coefficient,
    default_resolution,
    dropout_rate=0.2,
    drop_connect_rate=0.2,
    depth_divisor=8,
    blocks_args=DEFAULT_BLOCKS_ARGS,
    model_name='efficientnet',
    include_top=True,
    weights=None,
    input_tensor=None,
    input_shape=None,
    pooling=None,
    classes=1000,
    classifier_activation='softmax',
    **kwargs,
):
    """Build an EfficientNet classifier or feature-extraction backbone.

    Args:
        width_coefficient: Scales the number of channels.
        depth_coefficient: Scales the number of block repeats.
        default_resolution: Default image height and width for classification.
        dropout_rate: Dropout before the classification layer.
        drop_connect_rate: Maximum rate used in residual blocks.
        depth_divisor: Round scaled channel counts to a multiple of this value.
        blocks_args: Settings for the seven stages in the backbone.
        model_name: Name of the Keras model.
        include_top: Include global pooling, dropout and the classifier.
        weights: None or a compatible local Keras weights file.
        input_tensor: Optional existing Keras input tensor.
        input_shape: Channels-last image shape (height, width, 3).
        pooling: With include_top=False, use None, 'avg', or 'max'.
        classes: Number of classifier outputs when include_top=True.
        classifier_activation: 'softmax' by default; None returns logits.

    Returns:
        A TensorFlow Keras model. Call preprocess_input on RGB images before
        using the model. For a U-Net backbone, use include_top=False and
        pooling=None, then select intermediate layers by their names.
    """
    # Check arguments and choose the input shape.
    if kwargs:
        raise TypeError('Unsupported keyword arguments: ' + ', '.join(kwargs))
    if weights is not None and not os.path.isfile(os.fspath(weights)):
        raise ValueError(
            'weights must be None or a compatible local Keras weights file; '
            'pretrained weights are not included'
        )
    if pooling not in (None, 'avg', 'max'):
        raise ValueError("pooling must be None, 'avg', or 'max'")
    if not 0 <= drop_connect_rate < 1:
        raise ValueError('drop_connect_rate must be in [0, 1)')
    if not isinstance(classes, int) or classes < 1:
        raise ValueError('classes must be a positive integer')
    if input_shape is None:
        input_shape = (
            (default_resolution, default_resolution, 3)
            if include_top else (None, None, 3)
        )
    if len(input_shape) != 3 or input_shape[-1] != 3:
        raise ValueError('input_shape must be channels-last (height, width, 3)')
    if any(
        dim is not None and (not isinstance(dim, int) or dim < 32)
        for dim in input_shape[:2]
    ):
        raise ValueError('height and width must be None or integers >= 32')

    if input_tensor is None:
        img_input = layers.Input(shape=input_shape)
    elif backend.is_keras_tensor(input_tensor):
        img_input = input_tensor
    else:
        img_input = layers.Input(tensor=input_tensor, shape=input_shape)

    bn_axis = 3
    activation = get_swish()

    # Stem: the first convolution reduces the image resolution by half.
    x = layers.Conv2D(
        round_filters(32, width_coefficient, depth_divisor),
        3,
        strides=(2, 2),
        padding='same',
        use_bias=False,
        data_format='channels_last',
        kernel_initializer=CONV_KERNEL_INITIALIZER(),
        name='stem_conv',
    )(img_input)
    x = layers.BatchNormalization(
        axis=bn_axis, momentum=0.99, epsilon=1e-3, name='stem_bn'
    )(x)
    x = layers.Activation(activation, name='stem_activation')(x)

    # MBConv stages: scale each stage and build its repeated blocks.
    num_blocks_total = sum(
        round_repeats(block_args.num_repeat, depth_coefficient)
        for block_args in blocks_args
    )
    block_num = 0
    for idx, block_args in enumerate(blocks_args):
        block_args = block_args._replace(
            input_filters=round_filters(
                block_args.input_filters, width_coefficient, depth_divisor
            ),
            output_filters=round_filters(
                block_args.output_filters, width_coefficient, depth_divisor
            ),
            num_repeat=round_repeats(block_args.num_repeat, depth_coefficient),
        )
        for bidx in range(block_args.num_repeat):
            # Only the first block in a stage may change the resolution.
            if bidx:
                block_args = block_args._replace(
                    input_filters=block_args.output_filters, strides=(1, 1)
                )
            if bidx >= len(string.ascii_lowercase):
                raise ValueError('Too many block repeats for qubvel-style layer names')
            drop_rate = drop_connect_rate * float(block_num) / num_blocks_total
            block_prefix = 'block{}{}_'.format(idx + 1, string.ascii_lowercase[bidx])
            x = mb_conv_block(
                x, block_args, activation, drop_rate=drop_rate, prefix=block_prefix
            )
            block_num += 1

    # Top convolution: produces the final spatial feature map.
    x = layers.Conv2D(
        round_filters(1280, width_coefficient, depth_divisor),
        1,
        padding='same',
        use_bias=False,
        data_format='channels_last',
        kernel_initializer=CONV_KERNEL_INITIALIZER(),
        name='top_conv',
    )(x)
    x = layers.BatchNormalization(
        axis=bn_axis, momentum=0.99, epsilon=1e-3, name='top_bn'
    )(x)
    x = layers.Activation(activation, name='top_activation')(x)

    # Classification head, or optional pooling for a feature extractor.
    if include_top:
        x = layers.GlobalAveragePooling2D(
            data_format='channels_last', name='avg_pool'
        )(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name='top_dropout')(x)
        x = layers.Dense(
            classes,
            activation=classifier_activation,
            kernel_initializer=DENSE_KERNEL_INITIALIZER(),
            name='probs',
        )(x)
    elif pooling == 'avg':
        x = layers.GlobalAveragePooling2D(
            data_format='channels_last', name='avg_pool'
        )(x)
    elif pooling == 'max':
        x = layers.GlobalMaxPooling2D(
            data_format='channels_last', name='max_pool'
        )(x)

    # Create the Keras model and load local weights, if provided.
    inputs = keras_utils.get_source_inputs(img_input) if input_tensor is not None else img_input
    model = models.Model(inputs, x, name=model_name)
    if weights is not None:
        model.load_weights(os.fspath(weights))
    return model



# ======================================================================
# 6. EfficientNet-B1 configuration
# ======================================================================

def EfficientNetB1(
    include_top=True,
    weights=None,
    input_tensor=None,
    input_shape=None,
    pooling=None,
    classes=1000,
    **kwargs,
):
    """Build EfficientNet-B1 for classification or as a backbone."""
    return EfficientNet(
        width_coefficient=1.0,
        depth_coefficient=1.1,
        default_resolution=240,
        dropout_rate=0.2,
        model_name='efficientnet-b1',
        include_top=include_top,
        weights=weights,
        input_tensor=input_tensor,
        input_shape=input_shape,
        pooling=pooling,
        classes=classes,
        **kwargs,
    )


if __name__ == '__main__':
    model = EfficientNetB1()
    model.summary()
