# finetune_vit.py
#
# HW9 Task 4 starter code
#
# Fine-tune a pretrained ViT-Base on the same 20-class Food-101 subset
# from Task 3, then compare against your from-scratch model.
#
# You need to:
#   1) Run the training loop below (it already works as-is)
#   2) Add loss tracking per epoch
#   3) Add test accuracy evaluation after each epoch
#   4) Plot training loss and test accuracy curves
#   5) Make a 4x4 grid of test predictions (green=right, red=wrong)
#   6) Print the total parameter count
#
# Setup:
#   pip install timm

import timm
import torch
import torch.nn as nn
from torchvision.datasets import Food101
import torchvision.transforms as T
from torch.utils.data import Subset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------
# Same 20 classes as Task 3. Don't change them.
# -----------------------------------------------------------

FOOD20_CLASSES = [
    'caesar_salad',     # 0
    'cheesecake',       # 1
    'chicken_wings',    # 2
    'chocolate_cake',   # 3
    'chocolate_mousse', # 4
    'club_sandwich',    # 5
    'donuts',           # 6
    'filet_mignon',     # 7
    'fish_and_chips',   # 8
    'french_fries',     # 9
    'fried_rice',       # 10
    'grilled_salmon',   # 11
    'hamburger',        # 12
    'ice_cream',        # 13
    'omelette',         # 14
    'pizza',            # 15
    'ramen',            # 16
    'spaghetti_bolognese',   # 17
    'spaghetti_carbonara',   # 18
    'steak',            # 19
]

def make_food20(split, transform):
    """Loads Food-101, keeps only the 20 classes above, remaps labels to 0-19."""
    full = Food101(root='./data',
        split=split, download=True,
        transform=transform)
    orig_labels = [
        full.class_to_idx[c]
        for c in FOOD20_CLASSES]
    indices = [
        i for i, (_, lbl)
        in enumerate(full._labels)
        if lbl in orig_labels]
    label_map = {
        orig: new for new, orig
        in enumerate(orig_labels)}
    subset = Subset(full, indices)
    return subset, label_map


# -----------------------------------------------------------
# Fine-tuning
# -----------------------------------------------------------

if __name__ == '__main__':

    # load pretrained ViT-Base
    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=True,
        num_classes=20)
    model = model.to(device)

    # transforms -- 224x224 to match what ViT-Base was pretrained on
    train_tf = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]),
    ])
    test_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]),
    ])

    train_subset, label_map = make_food20(
        'train', train_tf)
    test_subset, _ = make_food20(
        'test', test_tf)

    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(
        test_subset, batch_size=32, shuffle=False)

    # the label_map dict maps original Food-101 labels (0-100)
    # to our 0-19 range. you need to apply it in the loop below.

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-5, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            labels = torch.tensor(
                [label_map[l.item()]
                 for l in labels])
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # -----------------------------------------------------------
    # your code below:
    #   - track and plot training loss per epoch
    #   - evaluate and plot test accuracy per epoch
    #   - 4x4 grid of test images with predicted vs true labels
    #   - print parameter count
    # -----------------------------------------------------------
