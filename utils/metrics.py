import time
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim


def compression_ratio(original_size, compressed_size):
    return original_size / compressed_size

def processing_time(func, *args):
    start = time.time()
    result = func(*args)
    end = time.time()
    return result, end - start

def quality_metrics(original, decompressed):
    try:
        if original.shape != decompressed.shape:
            decompressed = cv2.resize(decompressed, (original.shape[1], original.shape[0]))

        psnr_val = psnr(original, decompressed)
        ssim_val = ssim(original, decompressed, channel_axis=-1)  # Untuk gambar RGB
    except Exception as e:
        print("SSIM Error:", e)
        psnr_val, ssim_val = 0, 0
    return {
        "PSNR": psnr_val,
        "SSIM": ssim_val
    }