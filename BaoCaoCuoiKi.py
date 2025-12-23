import cv2
import numpy as np
import gradio as gr

def process_image(image_bgr):

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Chọn Vùng Nhiễu
    _, mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Inpainting
    restored = cv2.inpaint(
        image_bgr,
        mask,
        inpaintRadius=3,
        flags=cv2.INPAINT_TELEA
    )

    # Denoising
    denoised = cv2.fastNlMeansDenoisingColored(
        restored,
        None,
        h=10,
        hColor=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # Clahe
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    final = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    return mask, restored, denoised, final

def restore_image_gradio(img):
    if img is None:
        return None, None, None, None, None

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    mask, restored, denoised, final = process_image(img_bgr)

    return (
        img,
        mask,
        cv2.cvtColor(restored, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
    )

demo = gr.Interface(
    fn=restore_image_gradio,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=[
        gr.Image(label="Ảnh gốc"),
        gr.Image(label="Vùng nhiễu"),
        gr.Image(label="Inpainted"),
        gr.Image(label="Denoised"),
        gr.Image(label="Final (CLAHE)")
    ],
    title="Khôi phục ảnh nhiễu",
    description="Inpainting + Denoising + CLAHE"
)

demo.launch()