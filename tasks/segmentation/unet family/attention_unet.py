import tensorflow as tf
import tensorflow.keras.layers as layers

def conv_block(x, kernelsize, filters, dropout, batchnorm=False):
    conv = layers.Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding="same")(x)
    if batchnorm:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)
    if dropout > 0:
        conv = layers.Dropout(dropout)(conv)
    conv = layers.Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding="same")(conv)
    if batchnorm:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)
    return conv

def encoder_block(x, num_filters, dropout, batchnorm):
    x = conv_block(x, kernelsize=3, filters=num_filters, dropout=dropout, batchnorm=batchnorm)
    x = conv_block(x, kernelsize=3, filters=num_filters, dropout=dropout, batchnorm=batchnorm)

    p = layers.MaxPool2D((2, 2))(x)
    return x, p

def attention_gate(skip_feature, gate_signal, inter_channels):
    """
    Soft Attention Gate Block

    Args:
        skip_feature: Feature map from encoder skip connection (finer resolution).
        gate_signal: Feature map from lower decoder level acting as guidance signal.
        inter_channels: Intermediate channels for projection space.
    """
    # 1. Upsample gating signal if spatial shapes do not match
    if gate_signal.shape[1] != skip_feature.shape[1] or gate_signal.shape[2] != skip_feature.shape[2]:
        stride_h = skip_feature.shape[1] // gate_signal.shape[1]
        stride_w = skip_feature.shape[2] // gate_signal.shape[2]
        upsampled_gate = layers.UpSampling2D(size=(stride_h, stride_w), interpolation="bilinear")(gate_signal)
    else:
        upsampled_gate = gate_signal

    # 2. Linear projections into intermediate channel space
    skip_projection = layers.Conv2D(inter_channels, (1, 1), padding="same", kernel_initializer="he_normal")(skip_feature)
    skip_projection = layers.BatchNormalization()(skip_projection)
    gate_projection = layers.Conv2D(inter_channels, (1, 1), padding="same", kernel_initializer="he_normal")(upsampled_gate)
    gate_projection = layers.BatchNormalization()(gate_projection)

    # 3. Combine projections & apply non-linear activation
    combined_features = layers.add([skip_projection, gate_projection])
    activated_features = layers.Activation("relu")(combined_features)

    # 4. Generate spatial attention coefficients
    attention_logits = layers.Conv2D(1, (1, 1), padding="same", kernel_initializer="he_normal")(activated_features)
    attention_weights = layers.Activation("sigmoid")(attention_logits)

    # 5. Scale original skip connection features
    weighted_skip_feature = layers.Multiply()([skip_feature, attention_weights])

    # 6. Final channel projection and normalization
    refined_output = layers.Conv2D(skip_feature.shape[-1], (1, 1), padding="same", kernel_initializer="he_normal")(weighted_skip_feature)
    refined_output = layers.BatchNormalization()(refined_output)

    return refined_output

def attention_unet(input_shape, num_classes=1, dropout=0.3, batchnorm=True):
    """ Inputs """
    inputs = layers.Input(input_shape, name="input_layer")

    """ Encoder """
    e1, p1 = encoder_block(inputs, 64, dropout=dropout, batchnorm=batchnorm)
    e2, p2 = encoder_block(p1, 128, dropout=dropout, batchnorm=batchnorm)
    e3, p3 = encoder_block(p2, 256, dropout=dropout, batchnorm=batchnorm)
    e4, p4 = encoder_block(p3, 512, dropout=dropout, batchnorm=batchnorm)

    """ Bottleneck """
    b = conv_block(p4, kernelsize=3, filters=1024, dropout=dropout, batchnorm=batchnorm)
    b = conv_block(b, kernelsize=3, filters=1024, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 4 """
    d4 = layers.UpSampling2D((2, 2), interpolation="bilinear")(b)
    # Gating signal = upsampled bottleneck (d4), Skip connection = e4
    e4_att = attention_gate(skip_feature=e4, gate_signal=d4, inter_channels=256)
    d4 = layers.Concatenate()([d4, e4_att])
    d4 = conv_block(d4, filters=512, kernelsize=3, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 3 """
    d3 = layers.UpSampling2D((2, 2), interpolation="bilinear")(d4)
    # Gating signal = upsampled d4 (d3), Skip connection = e3
    e3_att = attention_gate(skip_feature=e3, gate_signal=d3, inter_channels=128)
    d3 = layers.Concatenate()([d3, e3_att])
    d3 = conv_block(d3, filters=256, kernelsize=3, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 2 """
    d2 = layers.UpSampling2D((2, 2), interpolation="bilinear")(d3)
    # Gating signal = upsampled d3 (d2), Skip connection = e2
    e2_att = attention_gate(skip_feature=e2, gate_signal=d2, inter_channels=64)
    d2 = layers.Concatenate()([d2, e2_att])
    d2 = conv_block(d2, filters=128, kernelsize=3, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 1 """
    d1 = layers.UpSampling2D((2, 2), interpolation="bilinear")(d2)
    # Gating signal = upsampled d2 (d1), Skip connection = e1
    e1_att = attention_gate(skip_feature=e1, gate_signal=d1, inter_channels=32)
    d1 = layers.Concatenate()([d1, e1_att])
    d1 = conv_block(d1, filters=64, kernelsize=3, dropout=dropout, batchnorm=batchnorm)

    """ Final Output """
    outputs = layers.Conv2D(num_classes, kernel_size=1, padding="same")(d1)

    if num_classes == 1:
        outputs = layers.Activation("sigmoid", name="output_mask")(outputs)
    else:
        outputs = layers.Activation("softmax", name="output_mask")(outputs)

    model = tf.keras.Model(inputs, outputs, name="Attention_UNet")
    return model


if __name__ == "__main__":
    input_shape = (256, 256, 3)
    model = attention_unet(input_shape)
    model.summary()