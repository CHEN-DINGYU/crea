import torch
from torchvision import datasets, transforms
import numpy as np

def load_dataset(dataset_name="CIFAR10"):
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    train = datasets.CIFAR10("./data", train=True,
                             download=True, transform=transform)
    test = datasets.CIFAR10("./data", train=False,
                            download=True, transform=transform)
    return train, test


def split_dirichlet(train_dataset, num_clients, alpha):
    labels = np.array(train_dataset.targets)
    K = 10
    idx_list = [np.where(labels == k)[0] for k in range(K)]

    client_indices = [[] for _ in range(num_clients)]

    for k in range(K):
        np.random.shuffle(idx_list[k])
        proportions = np.random.dirichlet(alpha * np.ones(num_clients))
        proportions = (np.cumsum(proportions) * len(idx_list[k])).astype(int)

        prev = 0
        for i, p in enumerate(proportions):
            client_indices[i].extend(idx_list[k][prev:p])
            prev = p

    return client_indices
