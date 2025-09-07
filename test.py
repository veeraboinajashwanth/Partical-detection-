import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
import os
import matplotlib.pyplot as plt
from torchvision import transforms, models
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

# Dataset paths
dataset_paths = {
    "27_RPM": "/Users/jashwanth/Desktop/27 RPM Check New and Old/Jashwanth/RGBVid_27.mat",
    "36_RPM": "/Users/jashwanth/Desktop/27 RPM Check New and Old/Jashwanth/RGBVid_36.mat",
    "45_RPM": "/Users/jashwanth/Desktop/27 RPM Check New and Old/Jashwanth/RGBVid_45.mat"
}

# Load and preprocess .mat files
def load_mat_data(mat_files):
    images = []
    for key, mat_file in mat_files.items():
        with h5py.File(mat_file, 'r') as f:
            key_name = list(f.keys())[0]
            frames = np.array(f[key_name])
            for i in range(frames.shape[0]):
                img = frames[i]
                if img.ndim == 2:  # Convert grayscale to RGB
                    img = np.stack([img] * 3, axis=-1)
                elif img.ndim == 3:
                    if img.shape[0] in [3, 4]:
                        img = np.transpose(img, (1, 2, 0))
                    if img.shape[-1] > 3:
                        img = img[:, :, :3]
                    elif img.shape[-1] == 1:
                        img = np.repeat(img, 3, axis=-1)
                images.append((img, key))
    return images

# Load datasets
images = load_mat_data(dataset_paths)

# Feature Extractor (ResNet-50)
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Sequential(
            nn.Linear(self.model.fc.in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256)
        )

    def forward(self, x):
        return nn.functional.normalize(self.model(x), p=2, dim=1)

# Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=128, latent_dim=30):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, input_dim),
            nn.Tanh()
        )

    def forward(self, x):
        compressed = self.encoder(x)
        reconstructed = self.decoder(compressed)
        return compressed, reconstructed

# Matching and Plotting
def find_most_similar_image(input_feature, reference_features):
    similarity_scores = cosine_similarity(input_feature.reshape(1, -1), reference_features)
    most_similar_idx = np.argmax(similarity_scores)
    return most_similar_idx

# Plot images side by side
def plot_images(input_img, matched_img, input_idx, matched_idx):
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(input_img)
    ax[0].set_title(f"Input Image (Index: {input_idx})")
    ax[0].axis("off")
    ax[1].imshow(matched_img)
    ax[1].set_title(f"Matched Image (Index: {matched_idx})")
    ax[1].axis("off")
    plt.show()

# Transformations
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Load trained models
feature_extractor = FeatureExtractor()
autoencoder = Autoencoder()
feature_extractor.load_state_dict(torch.load("/Users/jashwanth/Desktop/RPM_FeatureExtractor.pth"))
autoencoder.load_state_dict(torch.load("/Users/jashwanth/Desktop/RPM_Autoencoder.pth"))
feature_extractor.eval()
autoencoder.eval()

# Load input image
input_idx = int(input("Enter index of image from dataset: "))
input_img, rpm_label = images[input_idx]
input_feature = feature_extractor(transform(input_img).unsqueeze(0)).detach().numpy()

# Load reference features
reference_features = []
for img, _ in images:
    feature = feature_extractor(transform(img).unsqueeze(0)).detach().numpy()
    reference_features.append(feature)
reference_features = np.array(reference_features).squeeze()

# Find most similar image
matched_idx = find_most_similar_image(input_feature, reference_features)
matched_img, _ = images[matched_idx]

# Plot matched images
plot_images(input_img, matched_img, input_idx, matched_idx)
