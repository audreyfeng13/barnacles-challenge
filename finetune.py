# This code is designed for running on Google Colab with GPU. 

import numpy as np
import cv2 as cv
import albumentations as A
import torch
from torch.utils.data import Dataset
import sys
import torch.optim as optim
import os

sys.path.append('/content/segment-anything-2')
from sam2.build_sam import build_sam2

checkpoint = '/content/segment-anything-2/checkpoints/sam2.1_hiera_small.pt'
config = 'configs/sam2.1/sam2.1_hiera_s.yaml'
model = build_sam2(config, checkpoint, device='cuda')

from sam2.sam2_image_predictor import SAM2ImagePredictor
predictor = SAM2ImagePredictor(model)

img1 = cv.imread('/content/mask1.png')
img1 = img1[455:1910, 1121:2526]
img2 = cv.imread('/content/mask2.png')
img2 = img2[228:1856, 955:2585]

def fill_mask(img, filename):
    b = img[:,:,0].astype(int)
    g = img[:,:,1].astype(int)
    r = img[:,:,2].astype(int)
    blue_mask = ((b - r > 30) & (b - g > 30)).astype(np.uint8) * 255

    _,thresh = cv.threshold(blue_mask,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    filled = thresh.copy()
    h, w = thresh.shape
    mask = np.zeros((h+2, w+2), np.uint8)
    cv.floodFill(filled, mask, (0,0), 255)
    filled_inv = cv.bitwise_not(filled)
    img_fg = thresh | filled_inv
    cv.imwrite(filename, img_fg)
    
fill_mask(img1, "/content/mask1_filled.png")
fill_mask(img2, "/content/mask2_filled.png")

TARGET_SIZE = (256, 256)

train_transform = A.Compose([
    A.SmallestMaxSize(max_size=TARGET_SIZE[0] * 2, p=1.0),
    A.RandomCrop(height=TARGET_SIZE[0], width=TARGET_SIZE[1], p=1.0),
    A.SquareSymmetry(p=1.0),
    A.Rotate(limit=30, p=0.3),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(std_range=(0.1, 0.2), p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    A.ToTensorV2(),
])

class BarnacleDataset(Dataset):
    def __init__(self, transform=None):
        self.pairs = [
            ('/content/img1.png', 
            '/content/mask1_filled.png', 
            [455, 1910, 1121, 2526]),
            ('/content/img2.png', 
            '/content/mask2_filled.png', 
            [228, 1856, 955, 2585])
        ]
        self.transform = transform

    def __len__(self):
        return len(self.pairs)*50

    def __getitem__(self, i):
        img_path, mask_path, crop = self.pairs[i//50]
        img = cv.imread(img_path)
        if img is None:
            img = cv.imread(img_path)  # retry once
        if img is None:
            raise ValueError(f"Could not read {img_path}")
        img = img[crop[0]:crop[1], crop[2]:crop[3]]
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        mask = cv.imread(mask_path, cv.IMREAD_GRAYSCALE)
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        return img, mask

dataset = BarnacleDataset(transform=train_transform)

def get_centers(mask):
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    centers = []
    for contour in contours:
        moments = cv.moments(contour)
        if moments["m00"] != 0:
            Cx = moments["m10"]/moments["m00"]
            Cy = moments["m01"]/moments["m00"]
        else: 
            Cx = 0
            Cy = 0
        centers.append((Cx, Cy))
    return centers

def read_batch(dataset):
    for _ in range(10):  # try up to 10 times
        try:
            i = np.random.randint(0, len(dataset))
            img, mask = dataset[i]
            if isinstance(img, torch.Tensor):
                img = img.numpy().transpose(1, 2, 0)
                mask = mask.numpy()
            centers = get_centers(mask)
            if len(centers) > 0:
                center = centers[np.random.randint(0, len(centers))]
                return img, mask, np.array([center]), 1
        except:
            continue
    return None, None, None, 0

# Freeze all parameters
for param in model.parameters():
    param.requires_grad = False

# Unfreeze only mask decoder
for param in model.sam_mask_decoder.parameters():
    param.requires_grad = True

trainable_params = filter(lambda p: p.requires_grad, model.parameters())
optimizer = optim.Adam(trainable_params, lr=1e-4)

scaler = torch.cuda.amp.GradScaler()

# No. of steps to train the model.
NO_OF_STEPS = 1000 # @param 

# Fine-tuned model name.
FINE_TUNED_MODEL_NAME = "fine_tuned_sam2"

# Initialize scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.2) # 500 , 250, gamma = 0.1
accumulation_steps = 4  # Number of steps to accumulate gradients before updating

for step in range(1, NO_OF_STEPS + 1):
   with torch.cuda.amp.autocast():
       image, mask, input_point, num_masks = read_batch(dataset)
       if image is None or mask is None or num_masks == 0:
           continue

       input_label = np.ones((num_masks, 1))
       if not isinstance(input_point, np.ndarray) or not isinstance(input_label, np.ndarray):
           continue

       if input_point.size == 0 or input_label.size == 0:
           continue

       predictor.set_image(image)
       mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(input_point, input_label, box=None, mask_logits=None, normalize_coords=True)
       if unnorm_coords.dim() == 2:
            unnorm_coords = unnorm_coords.unsqueeze(0)
       if labels.dim() == 1:
            labels = labels.unsqueeze(0)
       labels = labels.squeeze(-1)

       if unnorm_coords is None or labels is None or unnorm_coords.shape[0] == 0 or labels.shape[0] == 0:
           continue

       sparse_embeddings, dense_embeddings = predictor.model.sam_prompt_encoder(
           points=(unnorm_coords, labels), boxes=None, masks=None,
       )

       batched_mode = unnorm_coords.shape[0] > 1
       high_res_features = [feat_level[-1].unsqueeze(0) for feat_level in predictor._features["high_res_feats"]]
       low_res_masks, prd_scores, _, _ = predictor.model.sam_mask_decoder(
           image_embeddings=predictor._features["image_embed"][-1].unsqueeze(0),
           image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
           sparse_prompt_embeddings=sparse_embeddings,
           dense_prompt_embeddings=dense_embeddings,
           multimask_output=True,
           repeat_image=batched_mode,
           high_res_features=high_res_features,
       )
       prd_masks = predictor._transforms.postprocess_masks(low_res_masks, predictor._orig_hw[-1])
       prd_mask = torch.sigmoid(prd_masks[:, 0])  # ADD THIS BACK
       gt_mask = torch.tensor(mask.astype(np.float32)).unsqueeze(0).cuda()
       seg_loss = (-gt_mask * torch.log(prd_mask + 0.000001) - (1 - gt_mask) * torch.log((1 - prd_mask) + 0.00001)).mean()

       inter = (gt_mask * (prd_mask > 0.5)).sum(1).sum(1)
       iou = inter / (gt_mask.sum(1).sum(1) + (prd_mask > 0.5).sum(1).sum(1) - inter)
       score_loss = torch.abs(prd_scores[:, 0] - iou).mean()
       loss = seg_loss + score_loss * 0.05

       # Apply gradient accumulation
       loss = loss / accumulation_steps
       scaler.scale(loss).backward()

       # Clip gradients
       torch.nn.utils.clip_grad_norm_(predictor.model.parameters(), max_norm=1.0)

       if step % accumulation_steps == 0:
           scaler.step(optimizer)
           scaler.update()
           scheduler.step()
           predictor.model.zero_grad()       

       if step % 500 == 0:
           FINE_TUNED_MODEL = FINE_TUNED_MODEL_NAME + "_" + str(step) + ".torch"
           torch.save(predictor.model.state_dict(), FINE_TUNED_MODEL)

       if step == 1:
           mean_iou = 0

       mean_iou = mean_iou * 0.99 + 0.01 * np.mean(iou.cpu().detach().numpy())

       if step % 100 == 0:
           print("Step " + str(step) + ":\t", "Accuracy (IoU) = ", mean_iou)

