import numpy as np

gallery_embeddings = np.load("embeddings/gallery_embeddings.npy")

# Cosine similarity için normalize zaten edildi
print("Index hazır")
print("Shape:", gallery_embeddings.shape)