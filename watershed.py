import numpy as np
import cv2 as cv

def count_barnacles(filename, crop):
    img_color = cv.imread(filename)
    img_color = img_color[crop[0]:crop[1], crop[2]:crop[3]]

    # Convert to LAB and extract lightness channel
    lab = cv.cvtColor(img_color, cv.COLOR_BGR2LAB)
    img = lab[:,:,0]
    
    # Mean brightness for adaptive threshold
    mean_brightness = np.mean(img)
    sure_fg_threshold = 0.1 + (mean_brightness / 255) * 0.3

    # Equalize brightness and reduce noise
    img = cv.equalizeHist(img)
    blur = cv.GaussianBlur(img, (5,5), 0)

    adaptive_thresh = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)
    cv.imwrite('debug_adaptive.png', adaptive_thresh)

    # Threshold, erode, and dilate to help separate barnacles
    kernel = np.ones((3,3), np.uint8)
    _, thresh = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    eroded = cv.erode(thresh, kernel, iterations=1)
    sure_bg = cv.dilate(thresh, kernel, iterations=3)

    # Distance transform and separate foreground 
    dist_transform = cv.distanceTransform(eroded, cv.DIST_L2, 5)
    _, sure_fg = cv.threshold(dist_transform, sure_fg_threshold * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    boundaries = cv.subtract(sure_bg, sure_fg)

    # Watershed
    _, markers = cv.connectedComponents(sure_fg)
    markers = markers + 1
    markers[boundaries == 255] = 0

    img_watershed = cv.imread(filename)
    img_watershed = img_watershed[crop[0]:crop[1], crop[2]:crop[3]]
    markers = cv.watershed(img_watershed, markers)

    # Remove border count
    markers[0,:] = 1
    markers[-1,:] = 1
    markers[:,0] = 1
    markers[:,-1] = 1

    # Visualize and count
    img_color[markers == -1] = [255, 0, 0]    
    count = len(np.unique(markers)[np.unique(markers) > 1])
    print(f"watershed barnacle count: {count} \n")
    return count

# img1
print("image 1")
count_barnacles('images/img1.png', [455, 1910, 1121, 2526])

# img2
print("image 2")
count_barnacles('images/img2.png', [228, 1856, 955, 2585])