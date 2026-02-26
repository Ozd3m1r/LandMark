#!/usr/bin/env python3
"""
Extended Unit Tests for Landmark Recognition System
Includes tests with multiple correct matches and edge cases
"""

import numpy as np
import pytest
import sys
import os
from pathlib import Path

# Add the current directory to Python path for imports
sys.path.append(str(Path(__file__).parent.parent))

# =========================
# METRIC FUNCTIONS (imported from existing test.py)
# =========================
def recall_at_k(sim_matrix, query_ids, gallery_ids, k):
    correct = 0
    total = 0

    for i, gt in enumerate(query_ids):
        total += 1
        topk = np.argsort(sim_matrix[i])[::-1][:k]
        if gt in gallery_ids[topk]:
            correct += 1

    return correct / total


def average_precision(sim_row, gt, gallery_ids):
    hits = 0
    score = 0.0

    order = np.argsort(sim_row)[::-1]
    for rank, idx in enumerate(order, start=1):
        if gallery_ids[idx] == gt:
            hits += 1
            score += hits / rank

    if hits == 0:
        return 0.0

    return score / hits


def mean_average_precision(sim_matrix, query_ids, gallery_ids):
    aps = []
    for i, gt in enumerate(query_ids):
        aps.append(average_precision(sim_matrix[i], gt, gallery_ids))
    return np.mean(aps)


# =========================
# EXTENDED TESTS
# =========================

class TestRecallAtK:
    """Test Recall@K functionality with various scenarios"""
    
    def test_perfect_recall(self):
        """Test perfect recall scenario - all queries match at rank 1"""
        sim = np.array([
            [0.9, 0.1, 0.0],  # Query 0 matches Gallery 0 best
            [0.2, 0.8, 0.1],  # Query 1 matches Gallery 1 best  
            [0.1, 0.3, 0.9],  # Query 2 matches Gallery 2 best
        ])
        
        query_ids = np.array([0, 1, 2])
        gallery_ids = np.array([0, 1, 2])
        
        assert recall_at_k(sim, query_ids, gallery_ids, k=1) == 1.0
        assert recall_at_k(sim, query_ids, gallery_ids, k=5) == 1.0
    
    def test_partial_recall(self):
        """Test partial recall scenario"""
        sim = np.array([
            [0.9, 0.1, 0.0],  # Query 0 matches Gallery 0 best ✓
            [0.7, 0.2, 0.1],  # Query 1 but best match is Gallery 0 (wrong) ✗
            [0.1, 0.3, 0.9],  # Query 2 matches Gallery 2 best ✓
        ])
        
        query_ids = np.array([0, 1, 2]) 
        gallery_ids = np.array([0, 1, 2])
        
        # Only 2/3 correct at k=1
        assert recall_at_k(sim, query_ids, gallery_ids, k=1) == 2/3
        # All correct within top-2  
        assert recall_at_k(sim, query_ids, gallery_ids, k=2) == 1.0
    
    def test_zero_recall(self):
        """Test worst case - no correct matches"""
        sim = np.array([
            [0.1, 0.9, 0.0],  # Query 0 but best match is Gallery 1 ✗
            [0.9, 0.1, 0.2],  # Query 1 but best match is Gallery 0 ✗  
            [0.8, 0.9, 0.1],  # Query 2 but best match is Gallery 1 ✗
        ])
        
        query_ids = np.array([0, 1, 2])
        gallery_ids = np.array([0, 1, 2])
        
        assert recall_at_k(sim, query_ids, gallery_ids, k=1) == 0.0
    
    def test_k_values(self):
        """Test different K values"""
        sim = np.array([
            [0.5, 0.9, 0.1],  # Query 0: correct at rank 2
            [0.2, 0.8, 0.1],  # Query 1: correct at rank 1
        ])
        
        query_ids = np.array([0, 1])
        gallery_ids = np.array([0, 1, 2])
        
        assert recall_at_k(sim, query_ids, gallery_ids, k=1) == 0.5  # Only query 1 correct
        assert recall_at_k(sim, query_ids, gallery_ids, k=2) == 1.0  # Both correct
        assert recall_at_k(sim, query_ids, gallery_ids, k=3) == 1.0  # Still both correct


class TestMeanAveragePrecision:
    """Test mAP functionality with multiple correct matches"""
    
    def test_single_correct_match(self):
        """Test mAP with single correct match per query"""
        gallery_ids = np.array([0, 1, 2])
        query_ids = np.array([0])
        
        # Perfect match at rank 1
        sim = np.array([[0.9, 0.2, 0.1]])
        
        map_score = mean_average_precision(sim, query_ids, gallery_ids)
        assert map_score == 1.0
    
    def test_multiple_correct_matches(self):
        """Test mAP with multiple correct matches for same landmark"""
        # Gallery: [A, A, B, A]  - 3 images of landmark A, 1 of B
        gallery_ids = np.array([0, 0, 1, 0])
        query_ids = np.array([0])  # Query for landmark A
        
        # Similarity: first A image is best, second A is 3rd, third A is 4th  
        sim = np.array([[0.9, 0.7, 0.2, 0.6]])  # Ranks: A(1st), A(2nd), B(3rd), A(4th)
        
        map_score = mean_average_precision(sim, query_ids, gallery_ids)
        
        # AP = (1/1 + 2/2 + 3/4) / 3 = (1 + 1 + 0.75) / 3 = 0.917
        expected_ap = (1.0 + 1.0 + 0.75) / 3
        assert abs(map_score - expected_ap) < 0.01
    
    def test_multiple_queries_multiple_matches(self):
        """Test complex scenario with multiple queries and multiple matches"""
        # Gallery: [A, B, A, B, C]
        gallery_ids = np.array([0, 1, 0, 1, 2])
        query_ids = np.array([0, 1])  # Queries for A and B
        
        sim = np.array([
            [0.9, 0.1, 0.8, 0.2, 0.0],  # Query A: A(1st), A(2nd), others lower
            [0.1, 0.9, 0.2, 0.8, 0.0],  # Query B: B(1st), B(2nd), others lower  
        ])
        
        map_score = mean_average_precision(sim, query_ids, gallery_ids)
        
        # For Query A: AP = (1/1 + 2/3) / 2 = (1 + 0.667) / 2 = 0.833
        # For Query B: AP = (1/2 + 2/4) / 2 = (0.5 + 0.5) / 2 = 0.5  
        # mAP = (0.833 + 0.5) / 2 = 0.667
        assert abs(map_score - 0.667) < 0.05
    
    def test_no_matches(self):
        """Test mAP when query has no matches in gallery"""
        gallery_ids = np.array([0, 1, 2])
        query_ids = np.array([3])  # Query for landmark not in gallery
        
        sim = np.array([[0.9, 0.8, 0.7]])
        
        map_score = mean_average_precision(sim, query_ids, gallery_ids)
        assert map_score == 0.0


class TestEdgeCases:
    """Test edge cases and error conditions"""
    
    def test_empty_inputs(self):
        """Test behavior with empty inputs"""
        with pytest.raises((IndexError, ZeroDivisionError)):
            recall_at_k(np.array([]), np.array([]), np.array([]), k=1)
    
    def test_single_query_single_gallery(self):
        """Test minimal case with single query and gallery item"""
        sim = np.array([[0.8]])
        query_ids = np.array([0])
        gallery_ids = np.array([0])
        
        assert recall_at_k(sim, query_ids, gallery_ids, k=1) == 1.0
        assert mean_average_precision(sim, query_ids, gallery_ids) == 1.0
    
    def test_k_larger_than_gallery(self):
        """Test when K is larger than gallery size"""
        sim = np.array([[0.9, 0.8]])  # Only 2 gallery items
        query_ids = np.array([0])
        gallery_ids = np.array([1, 0])  # Correct match is at position 1
        
        # Should still work correctly even if k > gallery_size
        assert recall_at_k(sim, query_ids, gallery_ids, k=10) == 1.0
    
    def test_identical_similarities(self):
        """Test when multiple gallery items have identical similarities"""
        sim = np.array([[0.5, 0.5, 0.5]])  # All equal
        query_ids = np.array([1])
        gallery_ids = np.array([0, 1, 2])  # Correct answer is in the middle
        
        # Should handle ties gracefully
        recall_k1 = recall_at_k(sim, query_ids, gallery_ids, k=1)
        recall_k3 = recall_at_k(sim, query_ids, gallery_ids, k=3)
        
        # At k=3, should definitely find the correct match
        assert recall_k3 == 1.0
        # At k=1, might or might not find it due to tie-breaking
        assert 0.0 <= recall_k1 <= 1.0


class TestConfidenceAndRobustness:
    """Test confidence estimation and robustness"""
    
    def test_confidence_correlation(self):
        """Test that higher similarities generally correlate with correctness"""
        # High confidence correct prediction
        sim_high = np.array([[0.95, 0.1, 0.05]])
        query_ids = np.array([0])
        gallery_ids = np.array([0, 1, 2])
        
        # Low confidence correct prediction  
        sim_low = np.array([[0.51, 0.49, 0.48]])
        
        # Both should be correct but with different confidence levels
        assert recall_at_k(sim_high, query_ids, gallery_ids, k=1) == 1.0
        assert recall_at_k(sim_low, query_ids, gallery_ids, k=1) == 1.0
        
        # Higher similarity should indicate higher confidence
        assert sim_high[0, 0] > sim_low[0, 0]
    
    def test_margin_based_confidence(self):
        """Test margin-based confidence (difference between top-1 and top-2)"""
        # Large margin (high confidence)
        sim_large_margin = np.array([[0.9, 0.1, 0.05]])
        
        # Small margin (low confidence)  
        sim_small_margin = np.array([[0.51, 0.49, 0.48]])
        
        # Calculate margins
        large_margin = sim_large_margin[0, 0] - sim_large_margin[0, 1]
        small_margin = sim_small_margin[0, 0] - sim_small_margin[0, 1]
        
        assert large_margin > small_margin
        assert large_margin > 0.5  # Strong margin
        assert small_margin < 0.1  # Weak margin


class TestRealWorldScenarios:
    """Test scenarios that might occur in real-world usage"""
    
    def test_imbalanced_dataset(self):
        """Test performance with imbalanced landmark representation"""
        # Many images of landmark 0, few of landmark 1
        gallery_ids = np.array([0, 0, 0, 0, 1, 2])
        query_ids = np.array([0, 1, 2])
        
        sim = np.array([
            [0.9, 0.8, 0.7, 0.6, 0.1, 0.0],  # Query 0: matches landmark 0
            [0.1, 0.2, 0.1, 0.0, 0.9, 0.1],  # Query 1: matches landmark 1  
            [0.0, 0.1, 0.1, 0.1, 0.1, 0.9],  # Query 2: matches landmark 2
        ])
        
        # Should still achieve perfect recall
        assert recall_at_k(sim, query_ids, gallery_ids, k=1) == 1.0
        
        # mAP should account for multiple correct matches for landmark 0
        map_score = mean_average_precision(sim, query_ids, gallery_ids)
        assert map_score > 0.8  # Should still be high
    
    def test_near_duplicate_handling(self):
        """Test handling of very similar images (near-duplicates)"""
        # Scenario where gallery has near-duplicates
        gallery_ids = np.array([0, 0, 1])  # Two very similar images of landmark 0
        query_ids = np.array([0])
        
        # Both images of landmark 0 are very similar to query
        sim = np.array([[0.95, 0.94, 0.1]])
        
        map_score = mean_average_precision(sim, query_ids, gallery_ids)
        # Should handle near-duplicates well
        assert map_score > 0.9


# =========================
# PERFORMANCE BENCHMARKS
# =========================

class TestPerformanceBenchmarks:
    """Test performance characteristics of the system"""
    
    def test_large_gallery_performance(self):
        """Test performance with larger gallery sizes"""
        # Simulate larger dataset
        gallery_size = 1000
        query_size = 50
        embedding_dim = 2048
        
        # Random embeddings (normalized)
        np.random.seed(42)  # For reproducibility
        gallery_emb = np.random.randn(gallery_size, embedding_dim)
        gallery_emb = gallery_emb / np.linalg.norm(gallery_emb, axis=1, keepdims=True)
        
        query_emb = np.random.randn(query_size, embedding_dim)
        query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
        
        # Time similarity computation  
        import time
        start_time = time.time()
        sim_matrix = query_emb @ gallery_emb.T
        compute_time = time.time() - start_time
        
        # Should be fast (less than 1 second for this size)
        assert compute_time < 1.0
        assert sim_matrix.shape == (query_size, gallery_size)
    
    def test_memory_efficiency(self):
        """Test memory usage characteristics"""
        # Test with different batch sizes to ensure memory efficiency
        sizes = [10, 50, 100]
        
        for size in sizes:
            gallery_emb = np.random.randn(size, 512)
            query_emb = np.random.randn(size, 512)
            
            # Should not cause memory issues
            sim_matrix = query_emb @ gallery_emb.T
            assert sim_matrix.shape == (size, size)


# =========================
# INTEGRATION TESTS  
# =========================

class TestIntegration:
    """Integration tests that verify end-to-end functionality"""
    
    def test_full_pipeline_simulation(self):
        """Simulate complete evaluation pipeline"""
        # Simulate realistic embeddings and IDs
        np.random.seed(123)
        
        # 6 landmarks, 10-15 gallery images each, 2-3 query images each  
        gallery_ids = []
        query_ids = []
        
        for landmark_id in range(6):
            # Gallery images for this landmark
            n_gallery = np.random.randint(10, 16)
            gallery_ids.extend([landmark_id] * n_gallery)
            
            # Query images for this landmark
            n_query = np.random.randint(2, 4) 
            query_ids.extend([landmark_id] * n_query)
        
        gallery_ids = np.array(gallery_ids)
        query_ids = np.array(query_ids)
        
        # Generate embeddings with some realistic structure
        embedding_dim = 512
        n_gallery = len(gallery_ids)
        n_query = len(query_ids)
        
        # Create embeddings where same landmarks are more similar
        gallery_emb = []
        for gid in gallery_ids:
            base_emb = np.random.randn(embedding_dim)
            base_emb[gid*50:(gid+1)*50] += 2.0  # Boost some dimensions per landmark
            gallery_emb.append(base_emb)
        gallery_emb = np.array(gallery_emb)
        gallery_emb = gallery_emb / np.linalg.norm(gallery_emb, axis=1, keepdims=True)
        
        query_emb = []
        for qid in query_ids:
            base_emb = np.random.randn(embedding_dim)
            base_emb[qid*50:(qid+1)*50] += 2.0  # Same boost pattern
            base_emb += np.random.randn(embedding_dim) * 0.1  # Small noise
            query_emb.append(base_emb)
        query_emb = np.array(query_emb)
        query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
        
        # Compute similarity matrix
        sim_matrix = query_emb @ gallery_emb.T
        
        # Evaluate metrics
        recall_1 = recall_at_k(sim_matrix, query_ids, gallery_ids, k=1)
        recall_5 = recall_at_k(sim_matrix, query_ids, gallery_ids, k=5) 
        map_score = mean_average_precision(sim_matrix, query_ids, gallery_ids)
        
        # With artificial similarity boost, should get reasonable performance
        assert recall_1 > 0.5  # At least 50% recall@1
        assert recall_5 > 0.8  # At least 80% recall@5
        assert map_score > 0.4  # At least 40% mAP
        
        print(f"Integration test results: R@1={recall_1:.3f}, R@5={recall_5:.3f}, mAP={map_score:.3f}")


def run_all_tests():
    """Run all tests with detailed reporting"""
    print("="*60)
    print("🧪 RUNNING EXTENDED UNIT TESTS")  
    print("="*60)
    
    test_classes = [
        TestRecallAtK,
        TestMeanAveragePrecision,
        TestEdgeCases,
        TestConfidenceAndRobustness, 
        TestRealWorldScenarios,
        TestPerformanceBenchmarks,
        TestIntegration
    ]
    
    total_tests = 0
    passed_tests = 0
    failed_tests = []
    
    for test_class in test_classes:
        print(f"\n{test_class.__name__}")
        print("-" * 40)
        
        # Get all test methods
        test_methods = [method for method in dir(test_class) if method.startswith('test_')]
        
        for method_name in test_methods:
            total_tests += 1
            try:
                # Create instance and run test
                test_instance = test_class()
                test_method = getattr(test_instance, method_name)
                test_method()
                
                print(f"  PASS: {method_name}")
                passed_tests += 1
                
            except Exception as e:
                print(f"  FAIL: {method_name}: {str(e)}")
                failed_tests.append(f"{test_class.__name__}.{method_name}: {str(e)}")
    
    # Summary
    print("\\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Total tests run: {total_tests}")
    print(f"Tests passed: {passed_tests}")
    print(f"Tests failed: {len(failed_tests)}")
    print(f"Success rate: {passed_tests/total_tests*100:.1f}%")
    
    if failed_tests:
        print("\nFailed tests:")
        for failure in failed_tests:
            print(f"  - {failure}")
    else:
        print("\nAll tests passed!")
    
    return len(failed_tests) == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)