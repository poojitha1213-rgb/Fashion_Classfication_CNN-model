import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def preprocess_image(image_file, target_size=(224,224)):
    img = Image.open(image_file).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)   # make sure float
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)       # apply correct scaling
    return img_array
