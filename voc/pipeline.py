from dataclasses import dataclass
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

from .io import Feedback


@dataclass
class Cluster:
    cluster_id: int
    feedback: list[Feedback]
    centroid_distance: list[float]

    @property
    def size(self) -> int:
        return len(self.feedback)

    def representative_samples(self, n: int = 10) -> list[Feedback]:
        """Return the n feedback items closest to the cluster centroid."""
        paired = sorted(zip(self.centroid_distance, self.feedback), key=lambda p: p[0])
        return [fb for _, fb in paired[:n]]


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Generate sentence embeddings locally. Returns an (n, d) numpy array."""
    model = SentenceTransformer(model_name)
    return model.encode(texts, show_progress_bar=True, normalize_embeddings=True)


def cluster_feedback(
    feedback: list[Feedback],
    embeddings: np.ndarray,
    k: int,
    seed: int = 42,
) -> list[Cluster]:
    """K-means cluster feedback items. Returns clusters sorted by size descending."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(embeddings)
    centers = km.cluster_centers_

    clusters: dict[int, Cluster] = {}
    for idx, label in enumerate(labels):
        dist = float(np.linalg.norm(embeddings[idx] - centers[label]))
        c = clusters.setdefault(int(label), Cluster(int(label), [], []))
        c.feedback.append(feedback[idx])
        c.centroid_distance.append(dist)

    return sorted(clusters.values(), key=lambda c: c.size, reverse=True)
