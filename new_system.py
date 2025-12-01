from paddleocr import PaddleOCR
import cv2
from matplotlib import pyplot as plt
import os

ocr = PaddleOCR(use_angle_cls=True, lang='en')
image_path ="C:/Users/lenovo/OneDrive/Desktop/Coding/data-ext/testing/maintest.png"

img = cv2.imread("testing/maintest.png", cv2.IMREAD_COLOR)

# plt.figure()
# plt.imshow(img)
# plt.show()
boxes = []
result = ocr.ocr(img, cls=True)[0]
for res in result:
    # getting top left
    min_x_coord = min(res[0][0][0], res[0][1][0], res[0][2][0], res[0][3][0])
    min_y_coord = min(res[0][0][1], res[0][1][1], res[0][2][1], res[0][3][1])
    
    max_x_coord = max(res[0][0][0], res[0][1][0], res[0][2][0], res[0][3][0])
    max_y_coord = max(res[0][0][1], res[0][1][1], res[0][2][1], res[0][3][1])
    
    origin = [min_x_coord,min_y_coord]
    width = max_x_coord-min_x_coord
    height = max_y_coord-min_y_coord
    
    boxes.append((origin[0], origin[1], width, height))
    
print(boxes)