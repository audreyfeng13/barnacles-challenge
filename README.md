# Barnacles Challenge

## Overview
Automated barnacle counting from field images using classical computer vision and deep learning. Built for the DALI Data Challenge.

## Approach
Tried three methods: 
1. **Watershed segmentation**: classical CV (OpenCV) approach to separate barnacles and draw masks using LAB colorspace, histogram equalization, and adaptive thresholding to increase robustness across lighting and contrast differences.
2. **SAM2 automatic segmentation**: used Meta's pretrained SAM 2 to count barnacles directly. 
3. **SAM2 finetuning**: finetuned SAM2's mask decoder on 2 labeled images with data augmentation, only produced results in terms of IoU.
Used findContours() to count masks.

## Results
| Method | img1 (GT: 1701) | img2 (GT: 397) |
|--------|---------|---------|
| Watershed | 1569 (-8%) | 767 (+93%) |
| SAM2 automatic | 1375 (-19%) | 561 (+41%) |
| SAM2 finetuned | 61% IoU | — |

## Files
- `barnacles.ipynb`: main notebook with full thought process and analysis.
- `count.py`: mask counting using contours (treated as baseline).
- `watershed.py` — watershed segmentation pipeline
- `sam.py` — SAM2 automatic mask generation
- `finetune.py` — SAM2 mask decoder finetuning (requires GPU, run on Google Colab)
- `images/` — input images and masks
- 

## Dependencies

# Barnacles Challenge

## Overview
Automated barnacle counting from field images for the DALI Data Challenge. Given an image of barnacle-covered rocks inside a wire frame, the objective is to automatically. count the barnacles inside the frame to prevent having to count manually. 

## Approach
Since only 2 labeled images were provided, training from scratch wasn't feasible. I explored three approaches:
1. **Baseline (Mask Counting)**: counted contours directly from provided labeled masks using OpenCV `findContours`. Used as ground truth: img1=1701, img2=397.
2. **Watershed Segmentation**: classical CV pipeline (OpenCV) using LAB colorspace, histogram equalization, Otsu thresholding, distance transform, and watershed to to increase robustness across lighting and contrast differences, and ultimately separate and count individual barnacles without labels.
3. **SAM2 (Segment Anything Model 2)**: Meta's pretrained model run in automatic mask generation mode, filtered by area to isolate barnacle-sized segments and count barnacles directly
4. **SAM2 Finetuning**: finetuned SAM2's mask decoder on the 2 labeled images using data augmentation (random crops, flips, rotations) using Google Colab GPU. IoU improved from 27% to 61% over 500 steps.

## Results
| Method | img1 (GT: 1701) | img2 (GT: 397) |
|--------|---------|---------|
| Watershed | 1569 (-8%) | 767 (+93%) |
| SAM2 automatic | 1375 (-19%) | 561 (+41%) |
| SAM2 finetuned | 61% IoU | — |

SAM2 was the most practical approach, as it has no labels required and reasonable accuracy on both images. Watershed worked well on high contrast images (img1) but failed on low contrast (img2). Finetuning showed clear learning but plateaued at ~61% IoU with only 2 training images, and prompted-mode finetuning didn't transfer to automatic mode, so an explicit count couldn't be produced. 

## Files
- `barnacles.ipynb`: main notebook with full analysis, thought process, and visualizations
- `count.py`: baseline mask contour counting
- `watershed.py`: watershed segmentation pipeline
- `sam.py`: SAM2 automatic mask generation
- `finetune.py`: SAM2 mask decoder finetuning (requires GPU)
- `images/`: input images, masks, and pre-computed debug outputs

## Installation
```bash
git clone https://github.com/audreyfeng13/barnacles-challenge.git
cd barnacles-challenge
pip install opencv-python albumentations torch torchvision pillow numpy
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

## Reproducing Results

**Baseline and Watershed**: run all cells in `barnacles.ipynb`

**SAM2**: set `RUN_SAM = True` in the notebook (takes a long time per image on CPU). Pre-computed results are shown by default.

**Finetuning**: upload `finetune.py` to Google Colab, set runtime to T4 GPU, upload images, and run. Takes ~30 min for 1000 steps.

## AI Usage
Used Claude as a coding assistant throughout the project for debugging, learning new libraries (OpenCV, PyTorch, Albumentations, SAM2), and understanding concepts. Used code templates from documentation online and other online resources. All design and content ideas came from me and my own research, and I made sure to understand any code given to me by Claude or online resources.