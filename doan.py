import cv2
import numpy as np

# Đọc ảnh gốc
image = cv2.imread(r'D:\opencv\anhbinheu.jpg')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Tạo mask tự động (ví dụ mask vùng sáng, bạn có thể điều chỉnh lại vùng đen/thủ công)
_, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)

# Inpainting
restored = cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

# Denoising
denoised = cv2.fastNlMeansDenoisingColored(restored, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)

# CLAHE
lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
cl = clahe.apply(l)
merged = cv2.merge((cl, a, b))
final = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
# Hiển thị & Lưu kết quả
cv2.imshow("Original", image)
cv2.imshow("Mask", mask)
cv2.imshow("Restored", restored)
cv2.imshow("Denoised", denoised)
cv2.imshow("Final - CLAHE", final)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite("final_restored.jpg", final)