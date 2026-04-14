#!/usr/bin/env python

##  example_for_InfoNCE_loss_unsupervised.py


"""
The goal of this script is to illustrate unsupervised metric learning with 
InfoNCE Loss.

Pay attention to the choice of the backbone model needed for generating the
embeddings in Lines (1) and (2) of the code below. Uncomment the one you want to
experiment with.  As shown, you can either choose ResNet-50 or the "homebrewed"
network defined in the MetricLearning class.

Also note the choice you need to make for the size of the embedding vectors.
"""

import random
import numpy
import torch
import os, sys

from DLStudio import *
from MetricLearning import *

"""
seed = 0           
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
numpy.random.seed(seed)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmarks=False
os.environ['PYTHONHASHSEED'] = str(seed)
"""

##  watch -d -n 0.5 nvidia-smi
##  tensorboard --logdir tb_log_dir

torch.set_printoptions(edgeitems=10_000, linewidth=120)

trunk_model =  "RESNET50"                                                                         ## (1)
#trunk_model =  "HOMEBREWED"                                                                      ## (2)

num_prototypes = 10                 ## for CIFAR-10

dls = DLStudio(
#                 dataroot = "/home/kak/ImageDatasets/CIFAR-10/",
#                 dataroot = "/mnt/cloudNAS3/Avi/ImageDatasets/CIFAR-10/",
                  dataroot = "./data/CIFAR-10/",
                  image_size = [32,32],
                  path_saved_model = "./saved_model",
                  learning_rate = 1e-4,
                  epochs = 10,
                  batch_size = 256,
                  use_gpu = True,
              )

metric_learner = MetricLearning(
                      dlstudio = dls,
                      embedDim = 256,                       ##  Size of the embedding vectors
                      trunk_model = trunk_model,
                      num_repeated_augmentations = 2,       ##  Each image in a batch will be subject to this many  
                 )                                          ##    additional augmentations for unsupervised clustering

##  The following load command invokes a dataloader that is used solely for
##  visualiztion and evaluation purposes.  For unsupervised training using InfoNCE,
##  the dataloader that is used is defined at the beginning of the "run_code_.." 
##  function in the MetricLearning class of DLStudio.  That loader generates 
##  transform-varient versions of each batch instance for stronger unsupervised 
##  learning.

dls.load_cifar_10_dataset_with_augmentation()
metric_learner.visualize_raw_data_with_tSNE("Raw data prior to unsupervised learning")

metric_learner.run_code_for_unsupervised_training_with_InfoNCE_loss(num_prototypes, unused_prototype_reinitialize=True)

metric_learner.visualize_clusters_with_tSNE("unsupervised_with_InfoNCE")

metric_learner.evaluate_metric_learning_performance("unsupervised_with_InfoNCE")

