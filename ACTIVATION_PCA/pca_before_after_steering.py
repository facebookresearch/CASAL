# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
# get to the parent directory
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(parent_dir)
import argparse

import pickle

import hydra

from ACTIVATION_PCA.activation_pca import get_contrastive_activation_pca_before_after
import torch




def activation_pca_before_after_steering(cfg, split="train"):

    activation_path = os.path.join(cfg.save_path_steering, "activations")
    with open(  
        activation_path
        + os.sep
        + f"activation_steering_activations_{split}.pkl", 'rb') as file:
        # Load the data from the pickle file
        activations = pickle.load(file)
    # Get the PCA of the activations and visualize it
    fig = get_contrastive_activation_pca_before_after(cfg, activations,
                                                       save_name=None, 
                                                       split=split,
                                                       steering_training="steering"
                                                      )

