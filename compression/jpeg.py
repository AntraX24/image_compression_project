import cv2

def jpeg_compress_decompress(img_path, output_path="outputs/jpeg_compressed.jpg", quality=50):
    img = cv2.imread(img_path)
    cv2.imwrite(output_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    decompressed = cv2.imread(output_path)
    return decompressed
