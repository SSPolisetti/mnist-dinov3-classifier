# Complete DINOv3 HuggingFace implementation
from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

import torch
from PIL import Image

class DINOv3FeatureExtractor:
    def __init__(self, model_name="facebook/dinov3-vitb16-pretrain-lvd1689m"):
        """Initialize DINOv3 with HuggingFace integration"""
        self.device = torch.device("mps" if torch.mps.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def extract_features(self, images, return_cls_token=True):
        """Extract features using DINOv3 HuggingFace model"""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        if return_cls_token:
            # Return CLS token for global features
            return outputs.last_hidden_state[:, 0]
        else:
            # Return all patch tokens for dense features
            return outputs.last_hidden_state[:, 1:]
    
    def get_patch_features(self, images, layer_idx=-1):
        """Get DINOv3 patch features from specific layer"""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            
        # Extract features from specific layer
        hidden_states = outputs.hidden_states[layer_idx]
        return hidden_states[:, 1:]  # Exclude CLS token


if __name__=="__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    # get mnist data set as tensors
    mnist_trainset = datasets.MNIST(root='./mnist/train', train=True, download=True, transform=transforms.ToTensor())
    mnist_testset = datasets.MNIST(root='./mnist/test', train=False, download=True, transform=transforms.ToTensor())


    train_loader = DataLoader(mnist_trainset, batch_size=128, num_workers=5)

    print("Loaded mnist dataset!")

    dinov3_extractor = DINOv3FeatureExtractor()

    train_embeddings = []
    train_labels = []

    for images, labels in tqdm(train_loader, desc="Train embeddings", unit="batch"):
        
        output = dinov3_extractor.extract_features(images)

        train_embeddings.append(output.cpu())
        train_labels.append(labels)

    test_loader = DataLoader(mnist_testset, batch_size=128, num_workers=5)

    test_embeddings = []
    test_labels = []

    for images, labels in tqdm(test_loader, desc="Test embeddings", unit="batch"):
        
        output = dinov3_extractor.extract_features(images)

        test_embeddings.append(output.cpu())
        test_labels.append(labels)

    train_save = {
        'embeddings' : torch.cat(train_embeddings),
        'labels' : torch.cat(train_labels)
    }

    test_save = {
        'embeddings' : torch.cat(test_embeddings),
        'labels' : torch.cat(test_labels)
    }

    torch.save(train_save, 'mnist/mnist_train_embeddings.pt')
    torch.save(test_save, 'mnist/mnist_test_embeddings.pt')

    print("Saved train and test embeddings")