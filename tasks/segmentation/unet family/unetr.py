import tensorflow as tf
import tensorflow.keras.layers as layers


# ─────────────────────────────────────────────────────────────────────────────
#  Standard Single Conv Block
# ─────────────────────────────────────────────────────────────────────────────
def conv_block(x, filters, kernel_size=3, batchnorm=True):
    x = layers.Conv2D(filters, kernel_size, padding="same", kernel_initializer="he_normal")(x)
    if batchnorm:
        x = layers.BatchNormalization(axis=-1)(x)
    x = layers.Activation("relu")(x)
    return x


# ─────────────────────────────────────────────────────────────────────────────
#  Deconv (Transposed Conv) Upsampling Block
# ─────────────────────────────────────────────────────────────────────────────
def deconv_block(x, filters):
    x = layers.Conv2DTranspose(filters, kernel_size=2, strides=2, padding="same", kernel_initializer="he_normal")(x)
    x = conv_block(x, filters)
    return x


# ─────────────────────────────────────────────────────────────────────────────
#  Patch Embedding & Transformer Encoder
# ─────────────────────────────────────────────────────────────────────────────
def patch_embedding(x, patch_size, embed_dim, grid_h, grid_w):
    x = layers.Conv2D(embed_dim, kernel_size=patch_size, strides=patch_size, padding="valid")(x)
    x = layers.Reshape((grid_h * grid_w, embed_dim))(x)
    return x


def transformer_block(x, embed_dim, num_heads, mlp_dim, dropout=0.0):
    shortcut = x
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)(x, x)
    x = layers.Add()([shortcut, x])

    shortcut = x
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dense(mlp_dim, activation="gelu")(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(embed_dim)(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)

    x = layers.Add()([shortcut, x])
    return x


# ─────────────────────────────────────────────────────────────────────────────
#  Skip Projection Block
# ─────────────────────────────────────────────────────────────────────────────
def skip_projection_block(x, filters, num_deconv_steps, grid_h, grid_w):
    embed_dim = x.shape[-1]

    # 1. Reshape sequence back to spatial shape (H/16, W/16, embed_dim)
    x = layers.Reshape((grid_h, grid_w, embed_dim))(x)

    # 2. Initial 1x1 Conv to reduce from embed_dim (768) down to skip channels
    x = layers.Conv2D(filters, kernel_size=1, padding="same", kernel_initializer="he_normal")(x)
    x = conv_block(x, filters)

    # 3. Apply progressive Deconv (Transposed Conv) blocks
    for _ in range(num_deconv_steps):
        x = deconv_block(x, filters)

    return x


# ─────────────────────────────────────────────────────────────────────────────
#  Decoder Block
# ─────────────────────────────────────────────────────────────────────────────
def unetr_decoder_block(x, skip, filters):
    # Upsample by 2x using Deconv
    x = layers.Conv2DTranspose(filters, kernel_size=2, strides=2, padding="same", kernel_initializer="he_normal")(x)

    # Merge skip connection
    if skip is not None:
        x = layers.Concatenate()([x, skip])

    # Feature extraction after fusion
    x = conv_block(x, filters)
    x = conv_block(x, filters)
    return x


# ─────────────────────────────────────────────────────────────────────────────
#  Complete UNETR 2D Architecture
# ─────────────────────────────────────────────────────────────────────────────
def unetr_2d(
    input_shape=(256, 256, 3),
    num_classes=1,
    patch_size=16,
    embed_dim=768,               # Standard ViT-Base
    num_heads=12,                # Standard ViT-Base
    mlp_dim=3072,                # Standard ViT-Base
    num_transformer_layers=12,   # Standard ViT-Base
    dropout=0.0
):
    H, W, C = input_shape
    grid_h, grid_w = H // patch_size, W // patch_size
    num_patches = grid_h * grid_w

    inputs = layers.Input(shape=input_shape, name="input_layer")

    # High-Resolution CNN Stem (enc0 @ H x W)
    enc0 = conv_block(inputs, filters=64)
    enc0 = conv_block(enc0, filters=64)

    # Patch & Position Embedding
    tokens = patch_embedding(inputs, patch_size, embed_dim, grid_h, grid_w)
    positions = tf.range(start=0, limit=num_patches, delta=1)
    pos_embed = layers.Embedding(input_dim=num_patches, output_dim=embed_dim)(positions)
    tokens = tokens + pos_embed

    # Transformer Encoder (Capturing Z3, Z6, Z9, Z12)
    transformer_skips = []
    skip_indices = [3, 6, 9, 12]

    x = tokens
    for i in range(1, num_transformer_layers + 1):
        x = transformer_block(x, embed_dim=embed_dim, num_heads=num_heads, mlp_dim=mlp_dim, dropout=dropout)
        if i in skip_indices:
            transformer_skips.append(x)

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    transformer_skips[-1] = x

    z3, z6, z9, z12 = transformer_skips

    # ────────────────────────────────────────────────────────────────────────
    # Skip Projections (Clean Deconv Upsampling)
    # ────────────────────────────────────────────────────────────────────────
    # Z3:  (H/16, W/16) -> 3 Deconv steps -> (H, W)
    z3 = skip_projection_block(z3, filters=64, num_deconv_steps=3, grid_h=grid_h, grid_w=grid_w)

    # Z6:  (H/16, W/16) -> 2 Deconv steps -> (H/2, W/2)
    z6 = skip_projection_block(z6, filters=128, num_deconv_steps=2, grid_h=grid_h, grid_w=grid_w)

    # Z9:  (H/16, W/16) -> 1 Deconv step  -> (H/4, W/4)
    z9 = skip_projection_block(z9, filters=256, num_deconv_steps=1, grid_h=grid_h, grid_w=grid_w)

    # Z12: (H/16, W/16) -> 1x1 Conv + Refine -> (H/8, W/8)
    z12 = skip_projection_block(z12, filters=512, num_deconv_steps=0, grid_h=grid_h, grid_w=grid_w)

    # ────────────────────────────────────────────────────────────────────────
    # Decoder Flow
    # ────────────────────────────────────────────────────────────────────────
    # (H/8, W/8) -> (H/4, W/4) + Z9
    d = unetr_decoder_block(z12, skip=z9, filters=256)

    # (H/4, W/4) -> (H/2, W/2) + Z6
    d = unetr_decoder_block(d, skip=z6, filters=128)

    # (H/2, W/2) -> (H, W) + Z3
    d = unetr_decoder_block(d, skip=z3, filters=64)

    # (H, W) + enc0
    d = unetr_decoder_block(d, skip=enc0, filters=64)

    # Output Layer
    outputs = layers.Conv2D(num_classes, kernel_size=1, padding="same")(d)
    outputs = layers.Activation("sigmoid" if num_classes == 1 else "softmax")(outputs)

    model = tf.keras.Model(inputs, outputs, name="UNETR_2D")
    return model


if __name__ == "__main__":
    model = unetr_2d(input_shape=(256, 256, 3))
    model.summary()