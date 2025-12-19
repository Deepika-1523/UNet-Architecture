import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model

IMG_SIZE = 256
BATCH = 4

TRAIN_IMG = r"C:\Users\play store\OneDrive\Desktop\project\data\train\images"
TRAIN_MASK = r"C:\Users\play store\OneDrive\Desktop\project\data\train\masks"
VAL_IMG   = r"C:\Users\play store\OneDrive\Desktop\project\data\val\images"
VAL_MASK  = r"C:\Users\play store\OneDrive\Desktop\project\data\val\masks"

def load_data(img_path, mask_path):
    images, masks = [], []
    for file in os.listdir(img_path):
        img = cv2.imread(os.path.join(img_path, file))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        mask = cv2.imread(os.path.join(mask_path, file), 0)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=-1)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)

X_train, Y_train = load_data(TRAIN_IMG, TRAIN_MASK)
X_val, Y_val = load_data(VAL_IMG, VAL_MASK)

def dice_loss(y_true, y_pred):
    smooth = 1.
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    return 1 - ((2. * intersection + smooth) /
                (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth))

def UNet():
    inputs = Input((IMG_SIZE, IMG_SIZE, 3))

    c1 = Conv2D(64,3,activation='relu',padding='same')(inputs)
    c1 = Conv2D(64,3,activation='relu',padding='same')(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(128,3,activation='relu',padding='same')(p1)
    c2 = Conv2D(128,3,activation='relu',padding='same')(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(256,3,activation='relu',padding='same')(p2)
    c3 = Conv2D(256,3,activation='relu',padding='same')(c3)

    u4 = UpSampling2D()(c3)
    m4 = concatenate([u4, c2])
    c4 = Conv2D(128,3,activation='relu',padding='same')(m4)

    u5 = UpSampling2D()(c4)
    m5 = concatenate([u5, c1])
    c5 = Conv2D(64,3,activation='relu',padding='same')(m5)

    outputs = Conv2D(1,1,activation='sigmoid')(c5)

    return Model(inputs, outputs)

model = UNet()
model.compile(optimizer='adam',
              loss=dice_loss,
              metrics=['accuracy'])

model.fit(X_train, Y_train,
          validation_data=(X_val, Y_val),
          epochs=30,
          batch_size=BATCH)

model.save("models/unet_stomach.h5")
print("✅ Model saved successfully")
