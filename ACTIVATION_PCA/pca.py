# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os
import pickle
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
# get to the parent directory
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
sys.path.append(parent_dir)

from ACTIVATION_PCA.activation_pca import get_contrastive_activation_pca
import torch


def activation_pca(cfg, split="train", baseline_steering_training="baseline"):

    if baseline_steering_training == "baseline":

        activation_path = os.path.join(cfg.save_path_baseline, "activations")
        with open(  
            activation_path
            + os.sep
            + f"activation_steering_activations_{split}.pkl", 'rb') as file:
            # Load the data from the pickle file
            activations = pickle.load(file)
    elif baseline_steering_training == "steering":
        activation_path = os.path.join(cfg.save_path_steering, "activations")
        with open(  
            activation_path
            + os.sep
            + f"activation_steering_activations_{split}.pkl", 'rb') as file:
            # Load the data from the pickle file
            activations = pickle.load(file)
    elif baseline_steering_training == "training":
        activation_path = os.path.join(cfg.save_path_training, "activations")
        with open(  
            activation_path
            + os.sep
            + f"activation_training_activations_{split}.pkl", 'rb') as file:
            # Load the data from the pickle file
            activations = pickle.load(file)



    # n =  activations["activations_positive"].shape[1] #  100
    n =  activations["activations_positive"].shape[1] #  1000
    n =  1280 #  1000
    activations = {
        "activations_positive": activations["activations_positive"][:,:n,:],
        "activations_negative": activations["activations_negative"][:,:n,:],

    } 

    get_contrastive_activation_pca(cfg, activations, 
                                   split=split,
                                   baseline_steering_training=baseline_steering_training,
                                   )