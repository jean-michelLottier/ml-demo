import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from copy import deepcopy


def start_exercise_kmeans():
    iris = datasets.load_iris()

    samples = iris.data

    x = samples[:, 0]
    y = samples[:, 1]

    sepal_length_width = np.array(list(zip(x, y)))

    # Step 1: Place K random centroids

    k = 3

    centroids_x = np.random.uniform(min(x), max(x), size=k)
    centroids_y = np.random.uniform(min(y), max(y), size=k)

    centroids = np.array(list(zip(centroids_x, centroids_y)))

    # To store the value of centroids when it updates
    centroids_old = np.zeros(centroids.shape)

    # Cluster labels (either 0, 1, or 2)
    labels = np.zeros(len(samples))

    # Initialize error:
    error = np.zeros(k)

    # Repeat Steps 2 and 3 until convergence:
    while not error.all():
        # Step 2: Assign samples to nearest centroid
        for i in range(len(samples)):
            labels[i] = assign_to_centroid(samples[i], centroids)

        # Step 3: Update centroids

        centroids_old = deepcopy(centroids)

        for i in range(k):
            points = [sepal_length_width[j]
                      for j in range(len(sepal_length_width))
                      if labels[j] == i]
            centroids[i] = np.mean(points, axis=0)
            error[i] = distance(centroids[i], centroids_old[i])

    colors = ['r', 'g', 'b']

    for i in range(k):
        points = []
        for j in range(len(sepal_length_width)):
            if labels[j] == i:
                points.append(sepal_length_width[j])
        points = np.array(points)
        # print(points)
        plt.scatter(points[:, 0], points[:, 1], c=colors[i], alpha=0.5)

    plt.scatter(centroids[:, 0], centroids[:, 1], marker='D', s=150)

    plt.xlabel('sepal length (cm)')
    plt.ylabel('sepal width (cm)')

    plt.show()


def distance(a, b):
    '''Distance formula'''
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2)**0.5


def assign_to_centroid(sample, centroids):
    '''A function that assigns the nearest centroid to a sample'''
    distance_to_centroids = [distance(sample, centroid)
                             for centroid in centroids]
    return np.argmin(distance_to_centroids)
