import cv2
import numpy as np

def preprocess_image(img):
    """
    Crop, convert color space, blur, resize, normalize
    Input: RGB image (H,W,3)
    Output: preprocessed float32 image shape (66,200,3)
    """
    # crop: remove sky and car hood (tune if needed)
    img = img[60:135, :, :]               # keep rows 60..134
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))      # (width, height)
    img = img.astype(np.float32) / 255.0
    return img

def random_flip(image, steering):
    # --- FIX ADDED HERE ---
    # Ensure steering is a float before flipping sign
    steering = float(steering) 
    # ----------------------
    
    if np.random.rand() < 0.5:
        image = np.fliplr(image)
        steering = -steering
    return image, steering

def random_translate(image, steering):
    # --- FIX ADDED HERE ---
    # Ensure steering is a float before calculation
    steering = float(steering)
    # ----------------------

    params = 100 
    trans_x = params * (np.random.rand() - 0.5)
    trans_y = 10 * (np.random.rand() - 0.5)
    
    steering += trans_x * 0.002 
    
    trans_m = np.float32([[1, 0, trans_x], [0, 1, trans_y]])
    height, width = image.shape[:2]
    image = cv2.warpAffine(image, trans_m, (width, height))
    
    return image, steering

def random_brightness(image):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    ratio = 1.0 + 0.4 * (np.random.rand() - 0.5)
    image[:, :, 2] = np.clip(image[:, :, 2] * ratio, 0, 255)
    image = cv2.cvtColor(image, cv2.COLOR_HSV2RGB)
    return image

def random_shadow(image):
    # simple shadow function
    h, w = image.shape[:2]
    x1, y1 = w * np.random.rand(), 0
    x2, y2 = w * np.random.rand(), h
    xm, ym = np.mgrid[0:h, 0:w][1], np.mgrid[0:h, 0:w][0]
    mask = np.zeros_like(image[:, :, 0])
    mask[((ym - y1) * (x2 - x1) - (xm - x1) * (y2 - y1)) > 0] = 1
    cond = mask == np.random.randint(2)
    s_ratio = np.random.uniform(0.6, 0.85)
    image[cond] = (image[cond] * s_ratio).astype(np.uint8)
    return image