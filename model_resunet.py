import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, BatchNormalization, Activation, add

def batchnorm_relu(inputs):
    x = BatchNormalization()(inputs)
    x = Activation("relu")(x)
    return x

def residual_block(inputs, num_filters, strides=1):
    # Shortcut path
    s = BatchNormalization()(inputs)
    s = Activation("relu")(s)
    
    # Convolutional path
    c = Conv2D(num_filters, (3, 3), padding="same", strides=strides)(s)
    c = BatchNormalization()(c)
    c = Activation("relu")(c)
    c = Conv2D(num_filters, (3, 3), padding="same", strides=1)(c)
    
    # Adjust shortcut if strides > 1 or channel numbers don't match
    if strides != 1 or inputs.shape[-1] != num_filters:
        s = Conv2D(num_filters, (1, 1), padding="same", strides=strides)(s)
        
    x = add([c, s])
    return x

def build_resunet(input_shape=(256, 256, 3)):
    inputs = Input(input_shape)
    
    # Initial Convolution
    x = Conv2D(64, (3, 3), padding="same")(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    # Encoding Path
    res1 = residual_block(x, 64)
    pool1 = MaxPooling2D((2, 2))(res1)
    
    res2 = residual_block(pool1, 128)
    pool2 = MaxPooling2D((2, 2))(res2)
    
    res3 = residual_block(pool2, 256)
    pool3 = MaxPooling2D((2, 2))(res3)
    
    # Bridge
    res4 = residual_block(pool3, 512)
    
    # Decoding Path
    up1 = UpSampling2D((2, 2))(res4)
    up1 = concatenate([up1, res3], axis=3)
    res5 = residual_block(up1, 256)
    
    up2 = UpSampling2D((2, 2))(res5)
    up2 = concatenate([up2, res2], axis=3)
    res6 = residual_block(up2, 128)
    
    up3 = UpSampling2D((2, 2))(res6)
    up3 = concatenate([up3, res1], axis=3)
    res7 = residual_block(up3, 64)
    
    # Output Layer
    outputs = Conv2D(1, (1, 1), padding="same", activation="sigmoid")(res7)
    
    model = tf.keras.Model(inputs, outputs, name="ResUNet")
    return model

if __name__ == '__main__':
    model = build_resunet()
    model.summary()
