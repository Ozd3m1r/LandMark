#!/usr/bin/env python3
"""
Comprehensive Evaluation System
Includes recall@k, mAP, error analysis, and performance benchmarks
"""

import numpy as np
import json
import time
import os
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import psutil
import torch
import argparse
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComprehensiveEvaluator:
    def __init__(self, embeddings_dir="embeddings"):
        """Initialize evaluator with embeddings"""
        self.embeddings_dir = embeddings_dir
        self.load_embeddings()
        
        # Performance tracking
        self.metrics = {}
        self.error_analysis = {
            'by_landmark': defaultdict(list),
            'by_confidence': defaultdict(list),
            'by_similarity_range': defaultdict(list),
            'failure_cases': []
        }
        
    def load_embeddings(self):
        """Load gallery and query embeddings"""
        try:
            self.gallery_emb = np.load(f"{self.embeddings_dir}/gallery_embeddings.npy")
            self.gallery_ids = np.load(f"{self.embeddings_dir}/gallery_landmark_ids.npy")
            self.query_emb = np.load(f"{self.embeddings_dir}/query_embeddings.npy")
            self.query_ids = np.load(f"{self.embeddings_dir}/query_landmark_ids.npy")
            
            logger.info(f"Loaded {self.gallery_emb.shape[0]} gallery and {self.query_emb.shape[0]} query embeddings")
            
        except Exception as e:
            logger.error(f"Failed to load embeddings: {e}")
            raise
            
    def compute_similarity_matrix(self):
        """Compute query-gallery similarity matrix"""
        start_time = time.time()
        sim_matrix = self.query_emb @ self.gallery_emb.T
        compute_time = time.time() - start_time
        
        logger.info(f"Similarity matrix computed in {compute_time:.3f}s")
        return sim_matrix, compute_time
        
    def recall_at_k(self, sim_matrix, k_values=[1, 5, 10, 20]):
        """Compute Recall@K for multiple K values"""
        results = {}
        
        for k in k_values:
            correct = 0
            total = 0
            
            for i, gt in enumerate(self.query_ids):
                total += 1
                topk = np.argsort(sim_matrix[i])[::-1][:k]
                
                if gt in self.gallery_ids[topk]:
                    correct += 1
                else:
                    # Track failure case
                    self.error_analysis['failure_cases'].append({
                        'query_idx': i,
                        'ground_truth': gt,
                        'top_k_predictions': self.gallery_ids[topk].tolist(),
                        'top_k_scores': sim_matrix[i][topk].tolist(),
                        'k': k
                    })
                
                # Track by landmark
                self.error_analysis['by_landmark'][gt].append({
                    'correct': gt in self.gallery_ids[topk],
                    'k': k,
                    'max_similarity': sim_matrix[i][topk[0]]
                })
            
            results[f'recall@{k}'] = correct / total
            
        return results
        
    def mean_average_precision(self, sim_matrix):
        """Compute mean Average Precision (mAP)"""
        aps = []
        
        for i, gt in enumerate(self.query_ids):
            # Find all matching gallery images for this landmark
            matching_indices = np.where(self.gallery_ids == gt)[0]
            
            if len(matching_indices) == 0:
                aps.append(0.0)
                continue
                
            # Sort by similarity
            order = np.argsort(sim_matrix[i])[::-1]
            
            # Compute average precision
            hits = 0
            score = 0.0
            
            for rank, idx in enumerate(order, start=1):
                if idx in matching_indices:
                    hits += 1
                    score += hits / rank
            
            if hits == 0:
                aps.append(0.0)
            else:
                aps.append(score / hits)
        
        return np.mean(aps)
        
    def compute_confidence_metrics(self, sim_matrix):
        """Analyze confidence and calibration"""
        confidences = []
        accuracies = []
        
        for i, gt in enumerate(self.query_ids):
            top1_idx = np.argmax(sim_matrix[i])
            confidence = sim_matrix[i][top1_idx]
            accuracy = 1.0 if self.gallery_ids[top1_idx] == gt else 0.0
            
            confidences.append(confidence)
            accuracies.append(accuracy)
            
            # Track by confidence range
            conf_range = f"{int(confidence*10)/10:.1f}-{int(confidence*10)/10+0.1:.1f}"
            self.error_analysis['by_confidence'][conf_range].append(accuracy)
        
        return {
            'mean_confidence': np.mean(confidences),
            'std_confidence': np.std(confidences),
            'confidence_accuracy_corr': np.corrcoef(confidences, accuracies)[0, 1]
        }
        
    def analyze_performance_by_similarity(self, sim_matrix):
        """Analyze performance across different similarity ranges"""
        similarity_ranges = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        
        for i, gt in enumerate(self.query_ids):
            top1_idx = np.argmax(sim_matrix[i])
            max_sim = sim_matrix[i][top1_idx] 
            accuracy = 1.0 if self.gallery_ids[top1_idx] == gt else 0.0
            
            for low, high in similarity_ranges:
                if low <= max_sim < high:
                    range_key = f"{low:.1f}-{high:.1f}"
                    self.error_analysis['by_similarity_range'][range_key].append({
                        'accuracy': accuracy,
                        'similarity': max_sim,
                        'query_idx': i
                    })
                    break
                    
    def benchmark_performance(self, sim_matrix):
        """Benchmark system performance metrics"""
        # Memory usage
        process = psutil.Process()
        memory_info = process.memory_info()
        
        # GPU memory if available
        gpu_memory = 0
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1024**2  # MB
        
        # Timing for different operations
        embedding_lookup_times = []
        search_times = []
        
        # Simulate search operations
        for i in range(min(100, len(self.query_emb))):
            # Time embedding lookup (simulation)
            start_time = time.perf_counter()
            _ = self.query_emb[i]
            embedding_lookup_times.append(time.perf_counter() - start_time)
            
            # Time search operation
            start_time = time.perf_counter()
            _ = np.argsort(sim_matrix[i])[::-1][:10]
            search_times.append(time.perf_counter() - start_time)
        
        return {
            'memory_usage_mb': memory_info.rss / 1024**2,
            'gpu_memory_mb': gpu_memory,
            'avg_embedding_lookup_ms': np.mean(embedding_lookup_times) * 1000,
            'avg_search_time_ms': np.mean(search_times) * 1000,
            'gallery_size': len(self.gallery_emb),
            'query_size': len(self.query_emb),
            'embedding_dim': self.gallery_emb.shape[1]
        }
        
    def generate_confusion_matrix(self, sim_matrix):
        """Generate confusion matrix for landmarks"""
        unique_landmarks = np.unique(self.query_ids)
        n_landmarks = len(unique_landmarks)
        
        confusion_matrix = np.zeros((n_landmarks, n_landmarks))
        landmark_to_idx = {lid: i for i, lid in enumerate(unique_landmarks)}
        
        for i, gt in enumerate(self.query_ids):
            top1_idx = np.argmax(sim_matrix[i])
            predicted = self.gallery_ids[top1_idx]
            
            gt_idx = landmark_to_idx[gt]
            pred_idx = landmark_to_idx.get(predicted, -1)
            
            if pred_idx >= 0:
                confusion_matrix[gt_idx][pred_idx] += 1
        
        return confusion_matrix, unique_landmarks
        
    def run_comprehensive_evaluation(self):
        """Run complete evaluation suite"""
        logger.info("Starting comprehensive evaluation...")
        
        # Compute similarity matrix
        sim_matrix, sim_compute_time = self.compute_similarity_matrix()
        
        # Core metrics
        recall_metrics = self.recall_at_k(sim_matrix)
        map_score = self.mean_average_precision(sim_matrix)
        
        # Advanced analysis
        confidence_metrics = self.compute_confidence_metrics(sim_matrix)
        self.analyze_performance_by_similarity(sim_matrix)
        performance_metrics = self.benchmark_performance(sim_matrix)
        confusion_matrix, landmarks = self.generate_confusion_matrix(sim_matrix)
        
        # Compile results
        results = {
            'core_metrics': {
                **recall_metrics,
                'mAP': map_score
            },
            'confidence_analysis': confidence_metrics,
            'performance_benchmarks': {
                **performance_metrics,
                'similarity_computation_time_s': sim_compute_time
            },
            'error_analysis': {
                'by_landmark': dict(self.error_analysis['by_landmark']),
                'by_confidence_range': {k: np.mean(v) for k, v in self.error_analysis['by_confidence'].items()},
                'by_similarity_range': {k: np.mean([x['accuracy'] for x in v]) for k, v in self.error_analysis['by_similarity_range'].items()},
                'failure_cases_count': len(self.error_analysis['failure_cases'])
            },
            'dataset_info': {
                'n_landmarks': len(landmarks),
                'gallery_images': len(self.gallery_emb),
                'query_images': len(self.query_emb),
                'landmark_distribution': dict(Counter(self.gallery_ids))
            }
        }
        
        return results, confusion_matrix, landmarks
        
    def visualize_results(self, results, confusion_matrix, landmarks, output_dir='evaluation_output'):
        """Create comprehensive visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Core metrics bar chart
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Recall@K
        k_values = [int(k.split('@')[1]) for k in results['core_metrics'].keys() if 'recall@' in k]
        recall_values = [results['core_metrics'][f'recall@{k}'] for k in k_values]
        
        ax1.bar(range(len(k_values)), recall_values, color='skyblue', alpha=0.7)
        ax1.set_xlabel('K values')
        ax1.set_ylabel('Recall@K')
        ax1.set_title('Recall@K Performance')
        ax1.set_xticks(range(len(k_values)))
        ax1.set_xticklabels([f'R@{k}' for k in k_values])
        
        for i, v in enumerate(recall_values):
            ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        # Performance by similarity range
        sim_ranges = list(results['error_analysis']['by_similarity_range'].keys())
        sim_accuracies = list(results['error_analysis']['by_similarity_range'].values())
        
        ax2.bar(sim_ranges, sim_accuracies, color='lightgreen', alpha=0.7)
        ax2.set_xlabel('Similarity Range')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy by Similarity Range')
        ax2.tick_params(axis='x', rotation=45)
        
        # Confusion Matrix
        if len(landmarks) <= 20:  # Only show if manageable size
            sns.heatmap(confusion_matrix, annot=True, fmt='.0f', 
                       xticklabels=landmarks, yticklabels=landmarks, ax=ax3)
            ax3.set_title('Confusion Matrix')
            ax3.set_xlabel('Predicted')
            ax3.set_ylabel('Actual')
        else:
            ax3.text(0.5, 0.5, f'Confusion Matrix\\n({len(landmarks)} landmarks)\\nToo large to display', 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Confusion Matrix (Too Large)')
        
        # Performance metrics summary
        perf_data = results['performance_benchmarks']
        metrics_text = f"""Performance Summary:
        
Memory Usage: {perf_data['memory_usage_mb']:.1f} MB
GPU Memory: {perf_data['gpu_memory_mb']:.1f} MB
Avg Search Time: {perf_data['avg_search_time_ms']:.3f} ms
Gallery Size: {perf_data['gallery_size']}
Query Size: {perf_data['query_size']}
Embedding Dim: {perf_data['embedding_dim']}

Core Metrics:
mAP: {results['core_metrics']['mAP']:.3f}
Recall@1: {results['core_metrics']['recall@1']:.3f}
Recall@5: {results['core_metrics']['recall@5']:.3f}"""
        
        ax4.text(0.05, 0.95, metrics_text, transform=ax4.transAxes,
                verticalalignment='top', fontfamily='monospace', fontsize=10)
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        ax4.set_title('System Summary')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
        
        logger.info(f"Visualization saved to {output_dir}/comprehensive_evaluation.png")
        
def main():
    parser = argparse.ArgumentParser(description='Comprehensive Evaluation System')
    parser.add_argument('--embeddings-dir', default='embeddings',
                       help='Directory containing embeddings')
    parser.add_argument('--output-dir', default='evaluation_output',
                       help='Output directory for results')
    parser.add_argument('--save-json', action='store_true',
                       help='Save results to JSON file')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations')
    
    args = parser.parse_args()
    
    # Run evaluation
    evaluator = ComprehensiveEvaluator(args.embeddings_dir)
    results, confusion_matrix, landmarks = evaluator.run_comprehensive_evaluation()
    
    # Print summary
    print("\\n" + "="*60)
    print("COMPREHENSIVE EVALUATION RESULTS")
    print("="*60)
    
    print("\nCore Metrics:")
    for metric, value in results['core_metrics'].items():
        print(f"  {metric}: {value:.3f}")
    
    print("\nConfidence Analysis:")
    for metric, value in results['confidence_analysis'].items():
        print(f"  {metric}: {value:.3f}")
    
    print("\\n⚡ Performance Benchmarks:")
    perf = results['performance_benchmarks']
    print(f"  Memory usage: {perf['memory_usage_mb']:.1f} MB")
    print(f"  Average search time: {perf['avg_search_time_ms']:.3f} ms")
    print(f"  Gallery size: {perf['gallery_size']} images")
    
    print("\nError Analysis:")
    err = results['error_analysis']
    print(f"  Failure cases: {err['failure_cases_count']}")
    print(f"  Landmarks analyzed: {results['dataset_info']['n_landmarks']}")
    
    # Save results
    if args.save_json:
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = f"{args.output_dir}/evaluation_results.json"
        
        # Convert numpy types for JSON serialization
        json_results = json.loads(json.dumps(results, default=lambda x: float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else str(x)))
        
        with open(output_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"\\n💾 Results saved to: {output_file}")
    
    # Generate visualizations
    if args.visualize:
        evaluator.visualize_results(results, confusion_matrix, landmarks, args.output_dir)
        print(f"\nVisualizations saved to: {args.output_dir}/")
    
    print("\nComprehensive evaluation completed!")
    
if __name__ == "__main__":
    main()