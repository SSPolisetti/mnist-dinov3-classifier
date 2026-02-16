import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class LogisticClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=10):
        super(LogisticClassifier, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for embeddings, labels in tqdm(train_loader, desc="Training", leave=False):
        embeddings, labels = embeddings.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(embeddings)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    
    return total_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for embeddings, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            embeddings, labels = embeddings.to(device), labels.to(device)
            
            outputs = model(embeddings)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(test_loader), 100. * correct / total


def main():
    # Load saved embeddings
    train_data = torch.load('mnist/mnist_train_embeddings.pt')
    test_data = torch.load('mnist/mnist_test_embeddings.pt')
    
    train_embeddings = train_data['embeddings']
    train_labels = train_data['labels']
    test_embeddings = test_data['embeddings']
    test_labels = test_data['labels']
    
    print(f"Train embeddings shape: {train_embeddings.shape}")
    print(f"Test embeddings shape: {test_embeddings.shape}")
    
    # Create datasets and dataloaders
    trainset = TensorDataset(train_embeddings, train_labels)
    testset = TensorDataset(test_embeddings, test_labels)
    
    train_loader = DataLoader(trainset, batch_size=256, shuffle=True)
    test_loader = DataLoader(testset, batch_size=256, shuffle=False)
    
    # Setup model
    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    input_dim = train_embeddings.shape[1]
    model = LogisticClassifier(input_dim, num_classes=10).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 50
    best_acc = 0
    
    print(f"\nTraining on {device}")
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_mnist_classifier.pt')
    
    print(f"\nBest Test Accuracy: {best_acc:.2f}%")


if __name__=="__main__":
    main()