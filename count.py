import cv2 as cv
import numpy as np

def count_masks(img, crop):
    img = img[crop[0]:crop[1], crop[2]:crop[3]]

    b = img[:,:,0].astype(int)
    g = img[:,:,1].astype(int)
    r = img[:,:,2].astype(int)

    blue_mask = ((b - r > 30) & (b - g > 30)).astype(np.uint8) * 255

    contours, hierarch = cv.findContours(blue_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    min_area = 50
    filtered_contours = [c for c in contours if cv.contourArea(c) > min_area]

    print(f"mask count: {len(filtered_contours)}\n")

img1 = cv.imread('images/mask2.png')
img2 = cv.imread('images/mask2.png')
print("image 1")
count_masks(img1, [455,1910,1121,2526])

print("image 2")
count_masks(img2, [228, 1856, 955, 2585])