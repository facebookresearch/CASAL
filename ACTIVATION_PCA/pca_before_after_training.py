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

from ACTIVATION_PCA.activation_pca import get_contrastive_activation_pca_before_after
import torch


def activation_pca_before_after_training(cfg, split="train"):


    activation_path_post_train = os.path.join(cfg.save_path_training, "activations")
    with open(  
        activation_path_post_train
        + os.sep
        + f"activation_training_activations_{split}.pkl", 'rb') as file:
        # Load the data from the pickle file
        activations_post_train = pickle.load(file)


    activation_path_pre_train = os.path.join(cfg.save_path_steering, "activations")
    with open(  
        activation_path_pre_train
        + os.sep
        + f"activation_steering_activations_{split}.pkl", 'rb') as file:
        # Load the data from the pickle file
        activations_pre_train = pickle.load(file)


    # n =  activations_post_train["activations_positive"].shape[1] #  100
    n =  activations_post_train["activations_positive"].shape[1] #  1000
    n =  1280 #  1000

    if cfg.task_name == "refusal":
        activations = {
            "activations_positive_steer": activations_post_train["activations_positive"][:,:n,:],
            "activations_negative_steer": activations_post_train["activations_negative"][:,:n,:],

            "activations_positive_baseline": activations_pre_train["activations_positive_baseline"][:,:n,:],
            "activations_negative_baseline": activations_pre_train["activations_negative_baseline"][:,:n,:],
        } 
    elif cfg.task_name == "entity-visual":
        activations = {
            "activations_positive_steer": activations_post_train["activations_positive"][:,:n,:],
            "activations_negative_steer": activations_post_train["activations_negative"][:,:n,:],

            "activations_positive_baseline": activations_pre_train["activations_positive_baseline"][:,:n,:],
            "activations_negative_baseline": activations_pre_train["activations_negative_baseline"][:,:n,:],
        }      
    elif cfg.task_name == "entity":

        activations = {
            "activations_positive_steer": activations_post_train["activations_positive"][:,:n,:],
            "activations_negative_steer": activations_post_train["activations_negative"][:,:n,:],
            # "prompt_type_positive": activations_post_train["prompt_type_positive"][:n],
            # "prompt_type_negative": activations_post_train["prompt_type_negative"][:n],

            "activations_positive_baseline": activations_pre_train["activations_positive_baseline"][:,:n,:],
            "activations_negative_baseline": activations_pre_train["activations_negative_baseline"][:,:n,:],
            # "prompt_type_positive_baseline": activations_pre_train["prompt_type_positive"][:n],
            # "prompt_type_negative_baseline": activations_pre_train["prompt_type_negative"][:n],
        }  
    
    #torch.allclose(activations_post_train["activations_positive"],activations_pre_train["activations_positive_baseline"],  atol=1e-1)  
    # Get the PCA of the activations and visualize it
    fig = get_contrastive_activation_pca_before_after(cfg, 
                                                      activations, 
                                                      split=split,
                                                      steering_training="training")





