import numpy as np
import argparse
import os
import cv2
import torch
from torchvision import models, transforms
import json
import time
import logging
from pathlib import Path
from PIL import Image
import warnings

# =========================
# AYARLAR VE KONFIGÜRASYON
# =========================
EMB_DIR = "embeddings"
CONFIG_FILE = "search_config.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Confidence strategy parameters
DEFAULT_CONFIG = {
    "threshold_strategy": "adaptive",  # "fixed", "adaptive", "margin"
    "similarity_threshold": 0.75,     # Fixed threshold
    "margin_threshold": 0.05,         # Top1-Top2 margin
    "adaptive_percentile": 90,         # Adaptive threshold percentile
    "min_confidence": 0.3,           # Minimum confidence for any prediction
    "top_k_default": 5,
    "verbose": False
}

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================
# KONFIGÜRASYON YÖNETİMİ
# =========================
def load_config():
    """Load search configuration"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
            # Merge with defaults
            for key, value in DEFAULT_CONFIG.items():
                if key not in config:
                    config[key] = value
            return config
        except Exception as e:
            logger.warning(f"Failed to load config: {e}, using defaults")
    
    return DEFAULT_CONFIG.copy()

def save_config(config):
    """Save search configuration"""
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save config: {e}")

# Load configuration
CONFIG = load_config()

# =========================
# MODEL VE TRANSFORM
# =========================
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Identity()
model = model.to(DEVICE).eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =========================
# VERİ YÜKLEME
# =========================
try:
    gallery_emb = np.load(f"{EMB_DIR}/gallery_embeddings.npy")
    gallery_ids = np.load(f"{EMB_DIR}/gallery_landmark_ids.npy")
    logger.info(f"Loaded gallery: {gallery_emb.shape[0]} embeddings")
except Exception as e:
    logger.error(f"Failed to load gallery embeddings: {e}")
    raise

# Compute adaptive threshold if needed
if CONFIG["threshold_strategy"] == "adaptive":
    # Compute pairwise similarities in gallery for calibration
    gallery_sims = gallery_emb @ gallery_emb.T
    # Remove diagonal (self-similarities)
    np.fill_diagonal(gallery_sims, -1)
    adaptive_threshold = np.percentile(gallery_sims, CONFIG["adaptive_percentile"])
    logger.info(f"Computed adaptive threshold: {adaptive_threshold:.3f}")
else:
    adaptive_threshold = None

# =========================
# YARDIMCI FONKSIYONLAR
# =========================
def load_and_embed_robust(img_path):
    """Robust image loading and embedding (no caching)"""
    try:
        # Try OpenCV first
        img = cv2.imread(str(img_path))
        if img is None:
            # Fallback to PIL
            pil_img = Image.open(img_path)
            if pil_img.mode == 'L':  # Grayscale
                pil_img = pil_img.convert('RGB')
            elif pil_img.mode == 'RGBA':  # Transparency
                pil_img = pil_img.convert('RGB')
            
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply transform
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)

        # Extract embedding
        with torch.no_grad():
            emb = model(img_tensor).cpu().numpy()

        # L2 normalize
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        
        return emb
        
    except Exception as e:
        logger.error(f"Error processing {img_path}: {e}")
        return None

def compute_confidence(similarities, strategy="adaptive"):
    """Compute confidence score based on different strategies"""
    if len(similarities) == 0:
        return 0.0
    
    top1 = similarities[0]
    top2 = similarities[1] if len(similarities) > 1 else 0.0
    
    if strategy == "fixed":
        return top1 if top1 >= CONFIG["similarity_threshold"] else 0.0
    
    elif strategy == "margin":
        margin = top1 - top2
        if margin >= CONFIG["margin_threshold"] and top1 >= CONFIG["min_confidence"]:
            return top1
        return 0.0
    
    elif strategy == "adaptive":
        if top1 >= adaptive_threshold and top1 >= CONFIG["min_confidence"]:
            # Additional margin check for extra confidence
            margin = top1 - top2
            margin_boost = min(margin / CONFIG["margin_threshold"], 1.0)
            return top1 * (0.7 + 0.3 * margin_boost)
        return 0.0
    
    else:
        return top1

def search_with_confidence(emb, topk):
    """Enhanced search with confidence estimation"""
    # Compute similarities
    sims = emb @ gallery_emb.T
    idx = np.argsort(sims[0])[::-1][:topk]
    similarities = sims[0][idx]
    
    # Compute confidence
    confidence = compute_confidence(similarities, CONFIG["threshold_strategy"])
    
    # Decision logic
    if confidence > 0.0:
        status = "KNOWN"
        result_ids = gallery_ids[idx]
        result_scores = similarities
    else:
        status = "UNKNOWN"
        result_ids = []
        result_scores = []
    
    return status, result_ids, result_scores, confidence

# =========================
# GELİŞMİŞ CLI
# =========================
def main():
    parser = argparse.ArgumentParser(
        description="Advanced Place Recognition Search System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python search.py --query image.jpg
  python search.py --query folder/ --topk 10 --strategy adaptive
  python search.py --query image.jpg --config-set similarity_threshold 0.8
        """
    )
    
    parser.add_argument("--query", required=True,
                        help="Single image or folder path")
    parser.add_argument("--topk", type=int, default=None,
                        help="Number of top results (default from config)")
    parser.add_argument("--strategy", choices=["fixed", "adaptive", "margin"],
                        help="Confidence strategy override")
    parser.add_argument("--threshold", type=float,
                        help="Similarity threshold override") 
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose output")
    parser.add_argument("--output", "-o", type=str,
                        help="Output results to JSON file")
    parser.add_argument("--benchmark", action="store_true",
                        help="Show timing information")
    
    # Configuration management
    config_group = parser.add_argument_group('configuration')
    config_group.add_argument("--config-show", action="store_true",
                             help="Show current configuration")
    config_group.add_argument("--config-set", nargs=2, metavar=('KEY', 'VALUE'),
                             help="Set configuration value")
    config_group.add_argument("--config-reset", action="store_true",
                             help="Reset to default configuration")
    
    args = parser.parse_args()
    
    # Handle configuration commands
    if args.config_show:
        print("Current Configuration:")
        print(json.dumps(CONFIG, indent=2))
        return
    
    if args.config_set:
        key, value = args.config_set
        try:
            # Try to parse as number first
            if '.' in value:
                value = float(value)
            elif value.isdigit():
                value = int(value)
            elif value.lower() in ['true', 'false']:
                value = value.lower() == 'true'
        except:
            pass  # Keep as string
        
        CONFIG[key] = value
        save_config(CONFIG)
        print(f"Set {key} = {value}")
        return
    
    if args.config_reset:
        CONFIG.clear()
        CONFIG.update(DEFAULT_CONFIG)
        save_config(CONFIG)
        print("Configuration reset to defaults")
        return
    
    # Apply command line overrides
    if args.verbose:
        CONFIG["verbose"] = True
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.strategy:
        CONFIG["threshold_strategy"] = args.strategy
    
    if args.threshold:
        CONFIG["similarity_threshold"] = args.threshold
    
    topk = args.topk if args.topk else CONFIG["top_k_default"]
    
    # Process query
    start_time = time.time() if args.benchmark else None
    
    if os.path.isdir(args.query):
        image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
        images = [
            os.path.join(args.query, f)
            for f in os.listdir(args.query)
            if f.lower().endswith(image_extensions)
        ]
    else:
        images = [args.query]
    
    results = []
    
    for img_path in images:
        if CONFIG["verbose"]:
            print(f"\nProcessing: {img_path}")
        
        emb = load_and_embed_robust(img_path)
        if emb is None:
            result = {
                "query": img_path,
                "status": "ERROR",
                "error": "Failed to load or process image"
            }
            results.append(result)
            if not args.output:
                print(f"[ERROR] {img_path}: Failed to process")
            continue

        status, ids, scores, confidence = search_with_confidence(emb, topk)
        
        result = {
            "query": img_path,
            "status": status,
            "confidence": float(confidence),
            "strategy": CONFIG["threshold_strategy"]
        }
        
        if status == "KNOWN":
            result["matches"] = [
                {"landmark_id": int(lid), "score": float(sc)}
                for lid, sc in zip(ids, scores)
            ]
        
        results.append(result)
        
        # Print results if not saving to file
        if not args.output:
            print(f"\nQuery: {img_path}")
            print(f"Status: {status}")
            print(f"Confidence: {confidence:.3f}")
            
            if status == "KNOWN":
                print("Matches:")
                for i, (lid, sc) in enumerate(zip(ids, scores), 1):
                    print(f"  Top-{i}: landmark_id={lid}, score={sc:.3f}")
    
    # Save results to file if requested
    if args.output:
        try:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {args.output}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    
    # Show benchmark results
    if args.benchmark and start_time:
        total_time = time.time() - start_time
        avg_time = total_time / len(images) if images else 0
        print(f"\nBenchmark Results:")
        print(f"Total time: {total_time:.3f}s")
        print(f"Average per image: {avg_time:.3f}s")
        print(f"Images processed: {len(images)}")

if __name__ == "__main__":
    main()