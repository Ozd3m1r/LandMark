import numpy as np

# =========================
# METRIC FONKSİYONLARI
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
# TEST 1: Recall@K
# =========================
def test_recall_at_k_perfect_match():
    """
    Her query Top-1'de doğruysa Recall@1 = 1.0 olmalı
    """
    sim = np.array([
        [0.9, 0.1, 0.0],
        [0.2, 0.8, 0.1],
        [0.1, 0.3, 0.9],
    ])

    query_ids = np.array([0, 1, 2])
    gallery_ids = np.array([0, 1, 2])

    r1 = recall_at_k(sim, query_ids, gallery_ids, k=1)
    assert r1 == 1.0


# =========================
# TEST 2: Multiple Ground Truth (mAP)
# =========================
def test_map_multiple_ground_truth():
    """
    Aynı landmark'a ait birden fazla gallery görseli varsa
    mAP doğru hesaplanmalı
    """
    # gallery: [A, A, B]
    gallery_ids = np.array([0, 0, 1])

    # tek query: A
    query_ids = np.array([0])

    # similarity: iki A üstte
    sim = np.array([[0.9, 0.8, 0.1]])

    map_score = mean_average_precision(sim, query_ids, gallery_ids)

    # AP = (1/1 + 2/2) / 2 = 1.0
    assert map_score == 1.0