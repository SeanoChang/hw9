# attention_viz.py
#
# HW9 Task 3 starter code
#
# You need to:
#   1) Copy the visTransformer inner classes from DLStudio's Transformers.py
#      into this file (AttentionHead, SelfAttention, BasicEncoder,
#      MasterEncoder, PatchEmbeddingGenerator). Do NOT modify the installed
#      DLStudio package directly.
#
#   2) In your copied AttentionHead.forward(), right after the softmax
#      line (Line (L) on Slide 32), add:
#
#          self.attention_weights = rowwise_softmax_normalizations.detach()
#
#   3) Thread those stored weights up through SelfAttention -> BasicEncoder
#      -> MasterEncoder so you can grab them from the top-level model.
#
#   4) Build a visTransformer that works on 64x64 Food-101 images with
#      8x8 patches (64 patches per image, attention maps are 65x65).
#      num_classes = 20.
#
#   5) Train for at least 20 epochs on the Food-101 subset below.
#
#   6) Visualize attention:
#      Part A - 4 correctly classified images, show class-token attention
#      Part B - 2 pairs of similar foods side by side
#
# Cite DLStudio wherever you reuse its code.

import torch
import torch.nn as nn
from torchvision.datasets import Food101
import torchvision.transforms as T
from torch.utils.data import Subset

# -----------------------------------------------------------
# These 20 classes are fixed. Don't change them.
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
# Your modified DLStudio classes go here.
# Copy them from Transformers.py and add attention storage.
# -----------------------------------------------------------

# ... your AttentionHead, SelfAttention, BasicEncoder,
#     MasterEncoder, PatchEmbeddingGenerator, and
#     your VisionTransformer wrapper class ...


# -----------------------------------------------------------
# Autograder function -- don't rename this or change the args.
# -----------------------------------------------------------

def extract_attention_weights(model, input_tensor):
    """
    Runs a forward pass through the model's encoder and returns
    the stored attention weights from every BasicEncoder layer.

    Args:
        model: your modified visTransformer. Needs to have a
            master_encoder (or whatever you called it) that can
            give back attention weights after a forward pass.
        input_tensor: shape (B, seq_len, embedding_size).
            Already has the class token position included.

    Returns:
        A list with one entry per BasicEncoder layer.
        Each entry is a tensor of shape
            (num_atten_heads, seq_len, seq_len).
    """
    # your code here
    pass


# -----------------------------------------------------------
# Training + visualization
# -----------------------------------------------------------

if __name__ == '__main__':
    # - build your model (64x64, 8x8 patches, 20 classes)
    # - load Food-101 with make_food20()
    # - train 20 epochs, plot loss, report accuracy
    # - Part A: pick 4 correct images from different classes,
    #   show original / full heatmap / class-token overlay
    # - Part B: pick 2 pairs of similar foods
    #   (bolognese vs carbonara, filet mignon vs steak, etc),
    #   show overlays side by side, discuss differences
    pass
