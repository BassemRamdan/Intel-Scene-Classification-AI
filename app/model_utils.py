import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image


# ----------------- FFNN -----------------
class SimpleFFNN(nn.Module):
    """Three-layer feed-forward baseline for 224x224 RGB scene images."""

    def __init__(self, input_size=224 * 224 * 3, num_classes=6):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        return self.fc3(x)


# ----------------- CNN -----------------
class SimpleCNN(nn.Module):
    """Three-block convolutional classifier for 224x224 RGB scene images."""

    def __init__(self, num_classes=6):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def get_transform():
    """Return deterministic evaluation preprocessing matching ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_checkpoint_state(weights_path, device):
    """Load raw state_dict or wrapped checkpoint safely with weights_only=True."""
    payload = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    return payload


def predict_probs(image, model, device):
    """Run deterministic forward inference and return class probability vector."""
    rgb_image = image.convert("RGB")
    img_tensor = get_transform()(rgb_image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()
    return probs


def predict_image(image, model, device, classes):
    """Return top predicted class label and confidence score."""
    probs = predict_probs(image, model, device)
    top_idx = int(probs.argmax())
    return classes[top_idx], float(probs[top_idx])


def extract_conv1_feature_maps(cnn_model, image, device):
    """Extract first convolutional layer feature maps shaped (C, H, W)."""
    rgb_image = image.convert("RGB")
    img_tensor = get_transform()(rgb_image).unsqueeze(0).to(device)
    cnn_model.eval()
    with torch.no_grad():
        features = cnn_model.conv1(img_tensor)
    return features.squeeze(0).cpu()


def snapshot_state_dict(model):
    """Return an isolated CPU copy of model weights for best-checkpoint tracking."""
    return {k: copy.deepcopy(v.detach().cpu()) for k, v in model.state_dict().items()}
