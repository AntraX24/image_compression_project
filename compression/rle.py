from PIL import Image
import numpy as np

def rle_encode(img_array):
    flat = img_array.flatten()
    encoded = []
    count = 1
    for i in range(1, len(flat)):
        if flat[i] == flat[i - 1]:
            count += 1
        else:
            encoded.append((flat[i - 1], count))
            count = 1
    encoded.append((flat[-1], count))
    return encoded

def rle_decode(encoded, shape):
    flat = []
    for val, count in encoded:
        flat.extend([val] * count)
    return np.array(flat, dtype=np.uint8).reshape(shape)
