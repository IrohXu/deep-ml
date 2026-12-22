import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    # Your code here

    points = np.array(points, dtype=float) # n, d
    centroids = np.array(initial_centroids, dtype=float)  # k, d

    for i in range(max_iterations):
        l2_dis = np.linalg.norm(points[:, np.newaxis] - centroids, axis=2)

        labels = np.argmin(l2_dis, axis=1)

        new_centroids = np.copy(centroids)
        for j in range(k):
            new_centroids[j] = np.mean(points[labels == j], axis=0)
        
        if np.allclose(new_centroids, centroids):
            break
        
        centroids = new_centroids
    final_centroids = [tuple(i) for i in centroids]
    return final_centroids