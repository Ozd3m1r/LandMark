#!/usr/bin/env python3
"""
Data Leakage Detection Tool
Detects potential data leakage between gallery and query sets by finding similar images.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
import hashlib
from PIL import Image
import warnings

def compute_image_hash(image_path, hash_type='phash'):
    """Compute perceptual hash of an image"""
    try:
        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            return None
            
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if hash_type == 'phash':
            # Perceptual hash (8x8)
            resized = cv2.resize(gray, (32, 32))
            dct = cv2.dct(np.float32(resized))
            dct_low = dct[:8, :8]
            med = np.median(dct_low)
            hash_bits = dct_low > med
            return hash_bits.flatten()
        elif hash_type == 'ahash':
            # Average hash
            resized = cv2.resize(gray, (8, 8))
            mean = np.mean(resized)
            return (resized > mean).flatten()
        elif hash_type == 'dhash':
            # Difference hash
            resized = cv2.resize(gray, (9, 8))
            diff = resized[:, 1:] > resized[:, :-1]
            return diff.flatten()
            
    except Exception as e:
        warnings.warn(f"Error processing {image_path}: {e}")
        return None

def hamming_distance(hash1, hash2):
    """Calculate Hamming distance between two binary hashes"""
    if hash1 is None or hash2 is None:
        return float('inf')
    return np.sum(hash1 != hash2)

def compute_histogram_similarity(img1_path, img2_path):
    """Compute histogram similarity between two images"""
    try:
        img1 = cv2.imread(str(img1_path))
        img2 = cv2.imread(str(img2_path))
        
        if img1 is None or img2 is None:
            return 0.0
            
        # Convert to HSV
        hsv1 = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
        
        # Compute histograms
        hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        
        # Compute correlation
        return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        
    except Exception as e:
        warnings.warn(f"Error computing histogram similarity: {e}")
        return 0.0

def get_image_paths(dataset_path):
    """Get all image paths organized by landmark and split"""
    image_paths = {'gallery': {}, 'query': {}}
    
    for landmark_dir in Path(dataset_path).iterdir():
        if not landmark_dir.is_dir() or landmark_dir.name in ['.qodo', 'embeddings', 'test']:
            continue
            
        landmark_name = landmark_dir.name
        
        # Gallery images
        gallery_dir = landmark_dir / 'Gallery'
        if gallery_dir.exists():
            gallery_images = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                gallery_images.extend(gallery_dir.glob(ext))
            image_paths['gallery'][landmark_name] = gallery_images
        
        # Query images  
        query_dir = landmark_dir / 'Query'
        if query_dir.exists():
            query_images = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                query_images.extend(query_dir.glob(ext))
            image_paths['query'][landmark_name] = query_images
    
    return image_paths

def check_data_leakage(dataset_path, similarity_threshold=0.95, hash_threshold=5):
    """
    Check for potential data leakage between gallery and query sets
    
    Args:
        dataset_path: Path to dataset
        similarity_threshold: Histogram similarity threshold (0-1)
        hash_threshold: Hamming distance threshold for perceptual hash
    """
    print("Checking for data leakage between gallery and query sets...")
    
    image_paths = get_image_paths(dataset_path)
    
    leakage_detected = []
    total_comparisons = 0
    
    # Check each landmark
    for landmark in image_paths['gallery'].keys():
        if landmark not in image_paths['query']:
            continue
            
        gallery_images = image_paths['gallery'][landmark]
        query_images = image_paths['query'][landmark]
        
        print(f"Checking {landmark}: {len(gallery_images)} gallery vs {len(query_images)} query images")
        
        # Compare each gallery image with each query image
        for gallery_img in gallery_images:
            gallery_hash = compute_image_hash(gallery_img, 'phash')
            
            for query_img in query_images:
                total_comparisons += 1
                
                # Compute perceptual hash similarity
                query_hash = compute_image_hash(query_img, 'phash')
                hash_distance = hamming_distance(gallery_hash, query_hash)
                
                # Compute histogram similarity
                hist_similarity = compute_histogram_similarity(gallery_img, query_img)
                
                # Check if images are too similar
                if hash_distance <= hash_threshold or hist_similarity >= similarity_threshold:
                    leakage_detected.append({
                        'landmark': landmark,
                        'gallery_image': gallery_img,
                        'query_image': query_img,
                        'hash_distance': hash_distance,
                        'histogram_similarity': hist_similarity
                    })
                    
                    print(f"POTENTIAL LEAKAGE DETECTED:")
                    print(f"   Gallery: {gallery_img.name}")
                    print(f"   Query: {query_img.name}")
                    print(f"   Hash distance: {hash_distance}")
                    print(f"   Histogram similarity: {hist_similarity:.3f}")
                    print()
    
    # Summary report
    print("="*60)
    print("DATA LEAKAGE ANALYSIS SUMMARY")
    print("="*60)
    print(f"Total image comparisons: {total_comparisons}")
    print(f"Potential leakage cases: {len(leakage_detected)}")
    
    if leakage_detected:
        print("DATA LEAKAGE DETECTED! Review the following cases:")
        for case in leakage_detected:
            print(f"  • {case['landmark']}: {case['gallery_image'].name} ↔ {case['query_image'].name}")
    else:
        print("NO DATA LEAKAGE DETECTED - Dataset appears clean!")
    
    return leakage_detected

def generate_leakage_report(leakage_cases, output_file='data_leakage_report.txt'):
    """Generate detailed leakage report"""
    with open(output_file, 'w') as f:
        f.write("DATA LEAKAGE DETECTION REPORT\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Total potential leakage cases: {len(leakage_cases)}\n\n")
        
        if leakage_cases:
            f.write("DETAILED CASES:\n")
            f.write("-" * 30 + "\n")
            
            for i, case in enumerate(leakage_cases, 1):
                f.write(f"\nCase {i}:\n")
                f.write(f"  Landmark: {case['landmark']}\n")
                f.write(f"  Gallery: {case['gallery_image']}\n")
                f.write(f"  Query: {case['query_image']}\n")
                f.write(f"  Hash distance: {case['hash_distance']}\n")
                f.write(f"  Histogram similarity: {case['histogram_similarity']:.3f}\n")
        else:
            f.write("No data leakage detected.\n")
    
    print(f"Detailed report saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Data Leakage Detection Tool')
    parser.add_argument('--dataset', type=str, default='.', 
                      help='Path to dataset directory')
    parser.add_argument('--similarity-threshold', type=float, default=0.95,
                      help='Histogram similarity threshold (0-1)')
    parser.add_argument('--hash-threshold', type=int, default=5,
                      help='Hamming distance threshold for perceptual hash')
    parser.add_argument('--report', type=str, default='data_leakage_report.txt',
                      help='Output report file')
    
    args = parser.parse_args()
    
    # Check for data leakage
    leakage_cases = check_data_leakage(
        args.dataset, 
        args.similarity_threshold, 
        args.hash_threshold
    )
    
    # Generate report
    generate_leakage_report(leakage_cases, args.report)

if __name__ == "__main__":
    main()