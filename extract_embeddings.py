import os
import cv2
import numpy as np
import torch
from torchvision import models, transforms
from tqdm import tqdm
import logging
import warnings
from PIL import Image, ImageOps
from pathlib import Path
import base64

# =========================
# AYARLAR
# =========================
DATASET_DIR = "C:\\Users\\omero\\Desktop\\Ete_Assingment\\Dataset"
EMB_DIR = "embeddings"
CACHE_DIR = "cache"
IMG_SIZE = 224
BATCH_SIZE = 16
MIN_RESOLUTION = 32  # Minimum image resolution
MAX_ASPECT_RATIO = 10  # Maximum aspect ratio
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(EMB_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Error tracking
ERROR_STATS = {
    'corrupted': 0,
    'too_small': 0,
    'bad_aspect_ratio': 0,
    'processing_error': 0,
    'total_processed': 0,
    'successful': 0
}

# =========================
# MODEL
# =========================
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Identity()
model = model.to(DEVICE).eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =========================
# YARDIMCI FONKSİYONLAR
# =========================
def get_cache_filename(path):
    """Generate simple cache filename from path"""
    # Convert path to safe filename using base64 encoding
    path_str = str(path).replace('\\', '/').replace(':', '_')
    safe_name = base64.b64encode(path_str.encode()).decode().replace('/', '_').replace('+', '-')
    return safe_name[:50] + '.npy'  # Limit length

def validate_image(path):
    """Validate image and return error type if any"""
    try:
        # Try to open with PIL first (more robust)
        with Image.open(path) as img:
            width, height = img.size
            
            # Check minimum resolution
            if width < MIN_RESOLUTION or height < MIN_RESOLUTION:
                return 'too_small', f"Resolution too low: {width}x{height}"
            
            # Check aspect ratio
            aspect_ratio = max(width, height) / min(width, height)
            if aspect_ratio > MAX_ASPECT_RATIO:
                return 'bad_aspect_ratio', f"Bad aspect ratio: {aspect_ratio:.2f}"
            
            # Check if image can be loaded
            img.verify()
            
        return None, None
        
    except Exception as e:
        return 'corrupted', str(e)

def load_image_robust(path):
    """Robust image loading with error handling"""
    global ERROR_STATS
    ERROR_STATS['total_processed'] += 1
    
    # Validate image first
    error_type, error_msg = validate_image(path)
    if error_type:
        ERROR_STATS[error_type] += 1
        logger.warning(f"Skipping {path}: {error_msg}")
        return None
    
    try:
        # Load with OpenCV
        img = cv2.imread(str(path))
        if img is None:
            # Fallback to PIL
            pil_img = Image.open(path)
            # Handle grayscale images
            if pil_img.mode == 'L':
                pil_img = pil_img.convert('RGB')
            elif pil_img.mode == 'RGBA':
                # Handle transparency
                pil_img = pil_img.convert('RGB')
            
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply transform
        img_tensor = transform(img)
        
        ERROR_STATS['successful'] += 1
        return img_tensor
        
    except Exception as e:
        ERROR_STATS['processing_error'] += 1
        logger.error(f"Error processing {path}: {e}")
        return None

def load_cached_embedding(path, cache_dir):
    """Load cached embedding if exists"""
    cache_filename = get_cache_filename(path)
    cache_path = Path(cache_dir) / cache_filename
    
    if cache_path.exists():
        try:
            return np.load(cache_path)
        except:
            # Remove corrupted cache file
            cache_path.unlink()
    
    return None

def save_cached_embedding(path, embedding, cache_dir):
    """Save embedding to cache"""
    cache_filename = get_cache_filename(path)
    cache_path = Path(cache_dir) / cache_filename
    
    try:
        np.save(cache_path, embedding)
    except Exception as e:
        logger.warning(f"Failed to cache embedding for {path}: {e}")

def l2_normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

# =========================
# ANA FONKSİYON
# =========================
def extract(split):
    embeddings = []
    landmark_ids = []
    landmark_map = {}
    lid = 0

    images = []

    for place in sorted(os.listdir(DATASET_DIR)):
        place_dir = os.path.join(DATASET_DIR, place, split)
        if not os.path.isdir(place_dir):
            continue

        if place not in landmark_map:
            landmark_map[place] = lid
            lid += 1

        for fname in os.listdir(place_dir):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                images.append((
                    os.path.join(place_dir, fname),
                    landmark_map[place]
                ))

    batch = []
    batch_ids = []

    for path, l_id in tqdm(images, desc=f"Extracting {split}"):
        # Check cache first
        cached_emb = load_cached_embedding(path, CACHE_DIR)
        if cached_emb is not None:
            # Use cached embedding
            embeddings.append(cached_emb.reshape(1, -1))
            landmark_ids.append(l_id)
            continue
        
        img = load_image_robust(path)
        if img is None:
            continue

        batch.append(img)
        batch_ids.append(l_id)

        if len(batch) == BATCH_SIZE:
            with torch.no_grad():
                feats = model(torch.stack(batch).to(DEVICE)).cpu().numpy()
            
            # Cache individual embeddings
            for i, (path, _) in enumerate(images[len(landmark_ids):len(landmark_ids)+len(batch_ids)]):
                save_cached_embedding(path, feats[i], CACHE_DIR)
            
            embeddings.append(feats)
            landmark_ids.extend(batch_ids)
            batch, batch_ids = [], []

    if batch:
        with torch.no_grad():
            feats = model(torch.stack(batch).to(DEVICE)).cpu().numpy()
        
        # Cache remaining embeddings  
        for i, (path, _) in enumerate(images[len(landmark_ids):len(landmark_ids)+len(batch_ids)]):
            save_cached_embedding(path, feats[i], CACHE_DIR)
        
        embeddings.append(feats)
        landmark_ids.extend(batch_ids)

    embeddings = np.vstack(embeddings)
    embeddings = l2_normalize(embeddings)

    return embeddings, np.array(landmark_ids)

# =========================
# ÇALIŞTIR
# =========================
g_emb, g_ids = extract("Gallery")
np.save(f"{EMB_DIR}/gallery_embeddings.npy", g_emb)
np.save(f"{EMB_DIR}/gallery_landmark_ids.npy", g_ids)

q_emb, q_ids = extract("Query")
np.save(f"{EMB_DIR}/query_embeddings.npy", q_emb)
np.save(f"{EMB_DIR}/query_landmark_ids.npy", q_ids)

print("\n" + "="*60)
print("EMBEDDING EXTRACTION SUMMARY")
print("="*60)
print(f"Total images processed: {ERROR_STATS['total_processed']}")
print(f"Successfully processed: {ERROR_STATS['successful']}")
print(f"Skipped - Corrupted: {ERROR_STATS['corrupted']}")
print(f"Skipped - Too small: {ERROR_STATS['too_small']}")
print(f"Skipped - Bad aspect ratio: {ERROR_STATS['bad_aspect_ratio']}")
print(f"Processing errors: {ERROR_STATS['processing_error']}")
print(f"Success rate: {ERROR_STATS['successful']/max(ERROR_STATS['total_processed'],1)*100:.1f}%")
print("Embedding extraction completed")
logger.info("Embedding extraction completed successfully")