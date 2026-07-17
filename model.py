import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, Activation
from tensorflow.keras.models import Model

def conv_block(input_tensor, num_filters):
    x = Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = Activation('relu')(x)
    x = Conv2D(num_filters, (3, 3), padding='same')(x)
    x = Activation('relu')(x)
    return x

def build_unet(input_shape=(256, 256, 3)):
    inputs = Input(input_shape)
    
    # --- Encoder ---
    c1 = conv_block(inputs, 32)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = conv_block(p1, 64)
    p2 = MaxPooling2D((2, 2))(c2)
    
    c3 = conv_block(p2, 128)
    p3 = MaxPooling2D((2, 2))(c3)
    
    c4 = conv_block(p3, 256)
    p4 = MaxPooling2D(pool_size=(2, 2))(c4)
    
    # --- Bottleneck ---
    c5 = conv_block(p4, 512)
    
    # --- Decoder ---
    u6 = Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = concatenate([u6, c4])
    c6 = conv_block(u6, 256)
    
    u7 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])
    c7 = conv_block(u7, 128)
    
    u8 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])
    c8 = conv_block(u8, 64)
    
    u9 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1])
    c9 = conv_block(u9, 32)
    
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c9)
    return Model(inputs=[inputs], outputs=[outputs], name="Baseline_Standard_UNet")

if __name__ == "__main__":
    model = build_unet()
    print("✅ Baseline UNet Ready! Params:", model.count_params())
