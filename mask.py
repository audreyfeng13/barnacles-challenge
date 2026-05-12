import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img_color = cv.imread('img1.png')
img_color = img_color[455:1910, 1121:2526]
img = cv.cvtColor(img_color, cv.COLOR_BGR2GRAY)
assert img is not None, "file could not be read, check with os.path.exists()"
blur = cv.GaussianBlur(img, (9,9), 0)
blurred = cv.GaussianBlur(img, (9,9), 0)
_, sure_fg = cv.threshold(blurred, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
cv.imwrite('debug_sure_fg.png', sure_fg)
edges = cv.Canny(blur, 400, 700)
#

kernel = np.ones((5,5), np.uint8)
closed = cv.morphologyEx(edges,cv.MORPH_CLOSE, kernel)

filled = closed.copy()
h, w = filled.shape
mask = np.zeros((h+2, w+2), np.uint8)
cv.floodFill(filled, mask, (0,0), 255)
filled = cv.bitwise_not(filled)
cv.imwrite('debug_filled.png', filled)

sure_bg = cv.dilate(closed,kernel,iterations = 1)
dist_transform = cv.distanceTransform(filled,cv.DIST_L2,5)
dist_transform = cv.distanceTransform(sure_fg, cv.DIST_L2, 5)
#print("dist max:", dist_transform.max())
cv.imwrite('debug_dist.png', (dist_transform / dist_transform.max() * 255).astype(np.uint8))

_, sure_fg = cv.threshold(dist_transform,0.7*dist_transform.max(),255,0)
sure_fg = np.uint8(sure_fg)
boundaries = cv.subtract(sure_bg,sure_fg)

_, markers = cv.connectedComponents(sure_fg)
markers = markers+1
markers[boundaries==255] = 0

img_color = cv.cvtColor(edges, cv.COLOR_GRAY2BGR)
markers = cv.watershed(img_color,markers)
img_color[markers == -1] = [255,0,0]
cv.imwrite('debug_watershed.png', img_color)
unique_markers = np.unique(markers)
count = len(unique_markers[unique_markers > 1])
print(count)

# print("sure_fg max:", sure_fg.max())
# print("sure_fg nonzero:", np.count_nonzero(sure_fg))
# print("dist_transform max:", dist_transform.max())

# contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
# filtered = [c for c in contours if 100 < cv.contourArea(c) < 5000]
# print(len(filtered))