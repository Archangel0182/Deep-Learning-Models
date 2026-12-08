import tensorflow as tf
import tensorflow.keras.layers as layers

def conv_block(x, kernelsize, filters, dropout, batchnorm=False):
    conv = layers.Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding="same")(x)
    if batchnorm is True:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)
    if dropout > 0:
        conv = layers.Dropout(dropout)(conv)
    conv = layers.Conv2D(filters, (kernelsize, kernelsize), kernel_initializer='he_normal', padding="same")(conv)
    if batchnorm is True:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)
    return conv

def res_conv_block(x, kernelsize, filters, dropout, batchnorm=False):
    """Residual Convolutional Block with Pre‑activation (BN→ReLU→Conv)"""
    shortcut = x

    # --- First Conv (Pre‑activation) ---
    if batchnorm:
        x = layers.BatchNormalization(axis=3)(x)
    x = layers.Activation('relu')(x)
    conv = layers.Conv2D(filters, (kernelsize, kernelsize), padding="same", kernel_initializer="he_normal")(x)

    # --- Second Conv (Pre‑activation) ---
    if batchnorm:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation('relu')(conv)
    if dropout > 0:
        conv = layers.SpatialDropout2D(dropout)(conv)   # SpatialDropout better for segmentation
    conv = layers.Conv2D(filters, (kernelsize, kernelsize), padding="same", kernel_initializer="he_normal")(conv)

    # --- Shortcut (only when channels differ) ---
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same", kernel_initializer="he_normal")(shortcut)
        # In pre‑activation, shortcut is usually not normalised (but we keep for consistency)
        if batchnorm:
            shortcut = layers.BatchNormalization(axis=3)(shortcut)

    # --- Residual Addition & Final Activation ---
    out = layers.add([shortcut, conv])
    return layers.Activation("relu")(out)

def encoder_block(x, num_filters, dropout, batchnorm, residual=False):
    block = res_conv_block if residual else conv_block
    x = block(x, 3, num_filters, dropout, batchnorm)
    x = block(x, 3, num_filters, dropout, batchnorm)
    return x, layers.MaxPool2D(2)(x)

def attention_gate(skip_feature, gate_signal, inter_channels):
    """
    Soft Attention Gate Block

    Args:
        skip_feature: Feature map from skip connection (finer resolution).
        gate_signal: Feature map from deeper layer acting as guidance (coarser resolution).
        inter_channels: Intermediate filters for attention projection space.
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

def att_unet3plus(input_shape, num_classes=1, dropout=0.3, batchnorm=True, deep_supervision=False):
    """ Inputs """
    inputs = layers.Input(input_shape, name="input_layer")

    """ Encoder """
    e1, p1 = encoder_block(inputs, 64, dropout=dropout, batchnorm=batchnorm, residual=False)
    e2, p2 = encoder_block(p1, 128, dropout=dropout, batchnorm=batchnorm, residual=True)
    e3, p3 = encoder_block(p2, 256, dropout=dropout, batchnorm=batchnorm, residual=True)
    e4, p4 = encoder_block(p3, 512, dropout=dropout, batchnorm=batchnorm, residual=True)

    """ Bottleneck (Preserved Double Conv Block) """
    e5 = conv_block(p4, kernelsize=3, filters=1024, dropout=dropout, batchnorm=batchnorm)
    e5 = conv_block(e5, kernelsize=3, filters=1024, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 4 """
    e1_d4 = layers.MaxPool2D((8, 8))(e1)
    e1_d4 = res_conv_block(e1_d4, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e2_d4 = layers.MaxPool2D((4, 4))(e2)
    e2_d4 = res_conv_block(e2_d4, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e3_d4 = layers.MaxPool2D((2, 2))(e3)
    e3_d4 = res_conv_block(e3_d4, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e4_d4 = res_conv_block(e4, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e5_d4 = layers.UpSampling2D((2, 2), interpolation="bilinear")(e5)
    e5_d4 = res_conv_block(e5_d4, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    # Attention: e5 acts as gating signal for shallow encoder skip features
    e1_d4_att = attention_gate(e1_d4, gate_signal=e5, inter_channels=32)
    e2_d4_att = attention_gate(e2_d4, gate_signal=e5, inter_channels=32)

    d4 = layers.Concatenate()([e1_d4_att, e2_d4_att, e3_d4, e4_d4, e5_d4])
    d4 = res_conv_block(d4, kernelsize=3, filters=320, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 3 """
    e1_d3 = layers.MaxPool2D((4, 4))(e1)
    e1_d3 = res_conv_block(e1_d3, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e2_d3 = layers.MaxPool2D((2, 2))(e2)
    e2_d3 = res_conv_block(e2_d3, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e3_d3 = res_conv_block(e3, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d4_d3 = layers.UpSampling2D((2, 2), interpolation="bilinear")(d4)
    d4_d3 = res_conv_block(d4_d3, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e5_d3 = layers.UpSampling2D((4, 4), interpolation="bilinear")(e5)
    e5_d3 = res_conv_block(e5_d3, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    # Attention: d4 acts as gating signal for shallow encoder skip feature
    e1_d3_att = attention_gate(e1_d3, gate_signal=d4, inter_channels=32)

    d3 = layers.Concatenate()([e1_d3_att, e2_d3, e3_d3, d4_d3, e5_d3])
    d3 = res_conv_block(d3, kernelsize=3, filters=320, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 2 """
    e1_d2 = layers.MaxPool2D((2, 2))(e1)
    e1_d2 = res_conv_block(e1_d2, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e2_d2 = res_conv_block(e2, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d3_d2 = layers.UpSampling2D((2, 2), interpolation="bilinear")(d3)
    d3_d2 = res_conv_block(d3_d2, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d4_d2 = layers.UpSampling2D((4, 4), interpolation="bilinear")(d4)
    d4_d2 = res_conv_block(d4_d2, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e5_d2 = layers.UpSampling2D((8, 8), interpolation="bilinear")(e5)
    e5_d2 = res_conv_block(e5_d2, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d2 = layers.Concatenate()([e1_d2, e2_d2, d3_d2, d4_d2, e5_d2])
    d2 = res_conv_block(d2, kernelsize=3, filters=320, dropout=dropout, batchnorm=batchnorm)

    """ Decoder 1 """
    e1_d1 = res_conv_block(e1, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d2_d1 = layers.UpSampling2D((2, 2), interpolation="bilinear")(d2)
    d2_d1 = res_conv_block(d2_d1, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d3_d1 = layers.UpSampling2D((4, 4), interpolation="bilinear")(d3)
    d3_d1 = res_conv_block(d3_d1, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d4_d1 = layers.UpSampling2D((8, 8), interpolation="bilinear")(d4)
    d4_d1 = res_conv_block(d4_d1, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    e5_d1 = layers.UpSampling2D((16, 16), interpolation="bilinear")(e5)
    e5_d1 = res_conv_block(e5_d1, kernelsize=3, filters=64, dropout=dropout, batchnorm=batchnorm)

    d1 = layers.Concatenate()([e1_d1, d2_d1, d3_d1, d4_d1, e5_d1])
    d1 = res_conv_block(d1, kernelsize=3, filters=320, dropout=dropout, batchnorm=batchnorm)

    """ Output Heads / Deep Supervision """
    act = "sigmoid" if num_classes == 1 else "softmax"

    out1 = layers.Conv2D(num_classes, 1, padding="same", activation=act, name="output_d1")(d1)

    if deep_supervision:
        out2 = layers.Conv2D(num_classes, 1, padding="same")(d2)
        out2 = layers.UpSampling2D((2, 2), interpolation="bilinear")(out2)
        out2 = layers.Activation(act, name="output_d2")(out2)

        out3 = layers.Conv2D(num_classes, 1, padding="same")(d3)
        out3 = layers.UpSampling2D((4, 4), interpolation="bilinear")(out3)
        out3 = layers.Activation(act, name="output_d3")(out3)

        out4 = layers.Conv2D(num_classes, 1, padding="same")(d4)
        out4 = layers.UpSampling2D((8, 8), interpolation="bilinear")(out4)
        out4 = layers.Activation(act, name="output_d4")(out4)

        out5 = layers.Conv2D(num_classes, 1, padding="same")(e5)
        out5 = layers.UpSampling2D((16, 16), interpolation="bilinear")(out5)
        out5 = layers.Activation(act, name="output_e5")(out5)

        outputs = [out1, out2, out3, out4, out5]
        model_name = "UNet3Plus_DeepSupervision"
    else:
        outputs = out1
        model_name = "UNet3Plus"

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)


if __name__ == "__main__":
    input_shape = (256, 256, 3)
    model = att_unet3plus(input_shape, deep_supervision=True)
    model.summary()