import numpy as np

gallery_emb = np.load("embeddings/gallery_embeddings.npy")
gallery_ids = np.load("embeddings/gallery_landmark_ids.npy")
query_emb = np.load("embeddings/query_embeddings.npy")
query_ids = np.load("embeddings/query_landmark_ids.npy")

sim = query_emb @ gallery_emb.T

def recall_at_k(k):
    correct = 0
    total = 0
    for i, gt in enumerate(query_ids):
        total += 1
        topk = np.argsort(sim[i])[::-1][:k]
        if gt in gallery_ids[topk]:
            correct += 1
    return correct / total

def mAP():
    aps = []
    for i, gt in enumerate(query_ids):
        order = np.argsort(sim[i])[::-1]
        hits, score = 0, 0
        for r, idx in enumerate(order, 1):
            if gallery_ids[idx] == gt:
                hits += 1
                score += hits / r
        aps.append(score / max(hits, 1))
    return np.mean(aps)

print("Recall@1:", recall_at_k(1))
print("Recall@5:", recall_at_k(5))
print("Recall@10:", recall_at_k(10))
print("mAP:", mAP())