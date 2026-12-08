import tensorflow as tf
from tensorflow.keras import layers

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

def unet3plus(input_shape, num_classes=1, dropout=0.3, batchnorm=True, deep_supervision=False):
    """ Inputs """
    inputs = layers.Input(input_shape, name="input_layer")

    """ Encoder """
    e1, p1 = encoder_block(inputs, 64, dropout=dropout, batchnorm=batchnorm, residual=False)
    e2, p2 = encoder_block(p1, 128, dropout=dropout, batchnorm=batchnorm, residual=True)
    e3, p3 = encoder_block(p2, 256, dropout=dropout, batchnorm=batchnorm, residual=True)
    e4, p4 = encoder_block(p3, 512, dropout=dropout, batchnorm=batchnorm, residual=True)

    """ Bottleneck """
    e5 = res_conv_block(p4, kernelsize=3, filters=1024, dropout=dropout, batchnorm=batchnorm)
    e5 = res_conv_block(e5, kernelsize=3, filters=1024, dropout=dropout, batchnorm=batchnorm)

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

    d4 = layers.Concatenate()([e1_d4, e2_d4, e3_d4, e4_d4, e5_d4])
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

    d3 = layers.Concatenate()([e1_d3, e2_d3, e3_d3, d4_d3, e5_d3])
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
    model = unet3plus(input_shape, deep_supervision=True)
    model.summary()