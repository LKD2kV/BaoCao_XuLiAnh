import cv2
import numpy as np
import gradio as gr


def restore_image(img):
    if img is None:
        return None, None, None
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
   # Chọn vùng bị nhiễu
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    # Inpainting
    inpainted = cv2.inpaint(img_bgr, mask, 2, cv2.INPAINT_TELEA)
    # Denoising
    denoised = cv2.fastNlMeansDenoisingColored(
        inpainted, None, 5, 10, 7, 21
    )
    # Histogram Correction
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1, tileGridSize=(16, 16))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    final = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)    
    return (
        img,
        cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
    )

