from PIL import Image
import numpy as np
import os
import cv2


from compression.rle import rle_encode, rle_decode
from compression.huffman import huffman_encode, huffman_decode
from compression.jpeg import jpeg_compress_decompress
from utils.metrics import compression_ratio, processing_time, quality_metrics

def load_image(path):
    return np.array(Image.open(path).convert('L'))


def evaluate_jpeg(path):
    original = cv2.imread(path)
    output_file = f"outputs/jpeg_{os.path.basename(path)}"
    compressed, time_taken = processing_time(jpeg_compress_decompress, path, output_file)
    compressed, time_taken = processing_time(jpeg_compress_decompress, path)
    cr = compression_ratio(os.path.getsize(path), os.path.getsize("jpeg_temp.jpg"))
    qm = quality_metrics(original, compressed)
    print(f"\n=== JPEG Compression ===")
    print(f"Compression Ratio: {cr:.2f}")
    print(f"Processing Time: {time_taken:.4f}s")
    print(f"PSNR: {qm['PSNR']:.2f}, SSIM: {qm['SSIM']:.4f}")

def save_image(img_array, filename):
    out_path = os.path.join("outputs", filename)
    Image.fromarray(img_array).save(out_path)
    print(f"Saved: {out_path}")

def evaluate(img, enc_func, dec_func, name, base_filename):
    compressed, enc_time = processing_time(enc_func, img)
    decompressed, dec_time = processing_time(dec_func, compressed, img.shape)

    cr = compression_ratio(img.size, len(compressed) if isinstance(compressed, list) else len(compressed) / 8)
    qm = quality_metrics(img, decompressed)

    print(f"\n=== {name} Compression ===")
    print(f"Compression Ratio: {cr:.2f}")
    print(f"Encoding Time: {enc_time:.4f}s, Decoding Time: {dec_time:.4f}s")
    print(f"PSNR: {qm['PSNR']:.2f}, SSIM: {qm['SSIM']:.4f}")

    save_image(decompressed, f"{name.lower()}_{base_filename}")

if __name__ == "__main__":
    img_paths = [
        "datasets/simple_image.png",
        "datasets/colorful_image.png",
        "datasets/photo_image.jpg"
    ]

    for path in img_paths:
        print(f"\nProcessing image: {path}")
        img = load_image(path)
        base_filename = os.path.basename(path)

        evaluate(img, rle_encode, rle_decode, "RLE", base_filename)
        evaluate(img, lambda x: huffman_encode(x)[0], lambda y, s: huffman_decode(y, huffman_encode(img)[1], s), "Huffman", base_filename)
