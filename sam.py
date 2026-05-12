import numpy as np
import cv2 as cv
import torch
from PIL import Image
import sys
sys.path.append('/Users/25audreyf/sam2')
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

# Load model
checkpoint = '/Users/25audreyf/sam2/checkpoints/sam2.1_hiera_small.pt'
config = 'configs/sam2.1/sam2.1_hiera_s.yaml'

model = build_sam2(config, checkpoint, device='cpu')
mask_generator = SAM2AutomaticMaskGenerator(
    model,
    points_per_side=64,
    min_mask_region_area=100,
    pred_iou_thresh=0.7,
    stability_score_thresh=0.8
)

def generate_masks(filename, crop):
    # Load and crop image
    img_color = cv.imread(filename)
    img_color = img_color[crop[0]:crop[1], crop[2]:crop[3]]
    img_rgb = cv.cvtColor(img1, cv.COLOR_BGR2RGB)


    # Generate masks
    masks = mask_generator.generate(img_rgb)

    # Visualize all masks
    img_display = img.copy()
    for mask in masks:
        color = np.random.randint(0, 255, 3).tolist()
        img_display[mask['segmentation']] = color

    filtered_masks = [m for m in masks if 500 < m['area'] < 8000]
    print(f"sam barnacle count: {len(filtered_masks)} \n")

print("image 1")
generate_masks('images/img1.png', [455, 1910, 1121, 2526])

print("image 2")
generate_masks('images/img2.png', [228, 1856, 955, 2585])