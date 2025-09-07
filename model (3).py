import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
import os
from torchvision import transforms, models
from sklearn.model_selection import train_test_split

# Dataset paths
dataset_paths = {
    "27_RPM": "/Users/jashwanth/Desktop/27 RPM Check New and Old/Jashwanth/RGBVid_27.mat",
    "36_RPM": "/Users/jashwanth/Desktop/27 RPM Check New and Old/Jashwanth/RGBVid_36.mat",
    "45_RPM": "/Users/jashwanth/Desktop/27 RPM Check New and Old/Jashwanth/RGBVid_45.mat"
}

# Custom Dataset
class ImageDataset(Dataset):
    def __init__(self, images, transform=None):
        self.images = images
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        if self.transform:
            image = self.transform(image)
        return image

# Load and preprocess .mat files
def load_mat_data(mat_files):
    images = []
    for key, mat_file in mat_files.items():
        with h5py.File(mat_file, 'r') as f:
            key_name = list(f.keys())[0]  # Assuming the first key contains frames
            frames = np.array(f[key_name])
            for i in range(frames.shape[0]):
                img = frames[i]
                if img.ndim == 2:  # Convert grayscale to RGB
                    img = np.stack([img] * 3, axis=-1)
                elif img.ndim == 3:
                    if img.shape[0] <= 4:  # Already in correct format (H, W, C)
                        img = img
                    else:  # Convert from (C, H, W) to (H, W, C)
                        img = np.transpose(img, (1, 2, 0))

                    if img.shape[-1] > 3:  # Ensure at most 3 channels
                        img = img[:, :, :3]
                images.append(img)
    return np.array(images, dtype=np.uint8)  # Ensure uint8 for PIL compatibility

# Load datasets
images = load_mat_data(dataset_paths)

# Normalize and resize transforms
transform = transforms.Compose([
    transforms.ToPILImage(),  # Convert NumPy array to PIL Image
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),  # Ensure 3 channels
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Train-test split
train_images, val_images = train_test_split(images, test_size=0.2, random_state=42)
train_dataset = ImageDataset(train_images, transform=transform)
val_dataset = ImageDataset(val_images, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Define CNN Model
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, 128)
    
    def forward(self, x):
        return self.model(x)

# Training function
def train_model(model, train_loader, val_loader, epochs=10, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.TripletMarginLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images in train_loader:
            images = images.to(device)
            batch_size = images.shape[0]

            if batch_size < 3:
                continue  # Skip batches that don't have enough samples for a triplet

            # Split into triplets (anchor, positive, negative)
            anchors = images[0:batch_size//3]
            positives = images[batch_size//3:2*(batch_size//3)]
            negatives = images[2*(batch_size//3):3*(batch_size//3)]

            embeddings_anchor = model(anchors)
            embeddings_positive = model(positives)
            embeddings_negative = model(negatives)

            loss = criterion(embeddings_anchor, embeddings_positive, embeddings_negative)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}")
    
    torch.save(model.state_dict(), "feature_extractor.pth")

# Initialize and train model
model = FeatureExtractor()
train_model(model, train_loader, val_loader)