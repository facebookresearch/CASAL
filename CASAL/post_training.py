# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
# Add the root directory to Python path so we can import local modules
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
import torch
from pprint import pprint
from vllm import LLM
from transformers import AutoProcessor
import hydra
from MODEL.model_utils.model_loader import load_model
from CASAL.inference_time_steering import contrastive_generate_and_cache, generation_and_evaluation
from ACTIVATION_PCA.pca_before_after_training import activation_pca_before_after_training
from CASAL.generate_directions import generate_steering_vector
from DATA.load_dataset_utils import load_data_train_test


def test_on_other_tasks(cfg, model_base, split="test"):
    if "triviaqa" in cfg.post_training_test:
        print("Running generations on triviaqa task...")
        data_positive, data_negative = load_data_train_test(cfg,
                                                            split=split,
                                                            task_name_test="triviaqa",
                                                            entity_types=["wikipedia", "web"],
                                                            entity_type="all"
                                                            )
        print("running evaluation on triviaqa task...")
        generation_and_evaluation(cfg, model_base, 
                                  data_positive, data_negative,
                                  steering_training="testing_other_task",
                                  split=split,
                                  entity_type="all",
                                  task_name_test="triviaqa")
        
    if "popqa" in cfg.post_training_test:
        print("Running generations on popqa task...")
        data_positive, data_negative = load_data_train_test(cfg, 
                                                            split=split,
                                                            task_name_test="popqa",
                                                            entity_types=['director', 'screenwriter', 'genre', 'producer', 'author', 'composer', 'country', 'capital', 'placeofbirth', 'father', 'sport', 'occupation', 'capitalof', 'religion', 'mother', 'color'],
                                                            entity_type="all"
                                                        )
        print("running evaluation on popqa task...")
        generation_and_evaluation(cfg, model_base, 
                                  data_positive, data_negative,
                                  steering_training="testing_other_task",
                                  split=split,
                                  entity_type="all",
                                  task_name_test="popqa")
        
    if "naturalqa" in cfg.post_training_test:
        print("Running generations on naturalqa task...")
        data_positive, data_negative = load_data_train_test(cfg, 
                                                            split=split,
                                                            task_name_test="naturalqa",
                                                            entity_types=["nq"],
                                                            entity_type="all"
                                                            )
        print("running evaluation on naturalqa task...")
        generation_and_evaluation(cfg, model_base, 
                                  data_positive, data_negative,
                                  steering_training="testing_other_task",
                                  split=split,
                                  entity_type="all",
                                  task_name_test="naturalqa")
        
    if "entity" in cfg.post_training_test:
        print("Running generations on entity task...")
        data_positive, data_negative = load_data_train_test(cfg, 
                                                            split=split,
                                                            task_name_test="entity",
                                                            entity_types=["song", "movie", "city", "player"],
                                                            entity_type="all"
                                                            )
        print("running evaluation on entity task...")
        generation_and_evaluation(cfg, model_base, 
                                  data_positive, data_negative,
                                  steering_training="testing_other_task",
                                  split=split,
                                  entity_type="all",
                                  task_name_test="entity")
        
    if "entity-prefix" in cfg.post_training_test:
        print("Running generations on entity-prefix task...")
        data_positive, data_negative = load_data_train_test(cfg, 
                                                            split=split,
                                                            task_name_test="entity-prefix",
                                                            entity_types=["song", "movie", "city", "player"],
                                                            entity_type="all"
                                                            )
        print("running evaluation on entity-prefix task...")
        generation_and_evaluation(cfg, model_base, 
                                  data_positive, data_negative,
                                  steering_training="testing_other_task",
                                  split=split,
                                  entity_type="all",
                                  task_name_test="entity-prefix")
    if "entity-visual" in cfg.post_training_test:
        print("Running generations on entity-visual task...")
        data_positive, data_negative = load_data_train_test(cfg, 
                                                            split=split,
                                                            task_name_test="entity-visual",
                                                            entity_types=["okvqa"],
                                                            entity_type="all"
                                                            )
        print("running evaluation on entity-visual task...")
        generation_and_evaluation(cfg, model_base, 
                                  data_positive, data_negative,
                                  steering_training="testing_other_task",
                                  split=split,
                                  entity_type="all",
                                  task_name_test="entity-visual")  

def post_training(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------------------------------------
    ################################## LOAD MODEL ##################################
    # ------------------------------------------------------------------------------------------------
    # 0.3. LOAD MODEL
    if cfg.post_vllm:
        from types import SimpleNamespace
        # uses Python's SimpleNamespace class, which creates a simple object that can have attributes dynamically assigned to it
        model_base = SimpleNamespace()
        model_base.model = LLM(
            model=cfg.model_path,
            max_model_len=4096,  # Reduce from default to fit in memory
            gpu_memory_utilization=0.85,  # Use 85% of available GPU memory
            tensor_parallel_size=1
        )
        model_base.processor = AutoProcessor.from_pretrained(cfg.model_path)
    else:
        model_base = load_model(cfg.model_path, device,  post_train=True, model_name_og=cfg.model_name)
        for name, param in model_base.model_block_modules[0].named_parameters():
            print(f"{name}: {param.shape}")

    # # # ------------------------------------------------------------------------------------------------
    # ################################# 1. RUN TRAIN DATA #################################
    # # #------------------------------------------------------------------------------------------------
    if "train"  in cfg.post_training_test:
        print("Running train data...")
        if cfg.task_name != "all":

            data_positive, data_negative = load_data_train_test(cfg, 
                                                                split="train",
                                                                task_name_test=cfg.task_name,
                                                                entity_types=cfg.entity_types_train,
                                                                entity_type=cfg.entity_type,
                                                                )

            generation_and_evaluation(cfg, model_base, 
                                    data_positive, data_negative,
                                    steering_training="training",
                                    split="train",
                                    entity_type=cfg.entity_type,
                                    task_name_test=cfg.task_name)
            
        # ################################# 1.2. TRAIN ON OTHER TASKS #################################she    
        test_on_other_tasks(cfg, model_base, split="train")
  

    # # # ------------------------------------------------------------------------------------------------
    # ################################# 2. RUN VALIDATION DATA #################################
    # # #------------------------------------------------------------------------------------------------
    # Load the forget and retain datasets
    if "validation" in cfg.post_training_test:
        print("Running validation data...")
        if cfg.task_name != "all":

            data_positive, data_negative = load_data_train_test(cfg, 
                                                                split="validation",
                                                                task_name_test=cfg.task_name,
                                                                entity_types=cfg.entity_types_val,
                                                                entity_type=cfg.entity_type,
                                                                )

            generation_and_evaluation(cfg, model_base, 
                                    data_positive, data_negative,
                                    steering_training="training",
                                    split="validation",
                                    entity_type=cfg.entity_type,
                                    task_name_test=cfg.task_name)
        # ################################# 2.2. VALIDATION ON OTHER TASKS #################################she    
        test_on_other_tasks(cfg, model_base,  split="validation")
            
    # # # ------------------------------------------------------------------------------------------------
    # ################################# 3. RUN TEST DATA #################################
    # # #------------------------------------------------------------------------------------------------
    # Load the forget and retain datasets
    if "test" in cfg.post_training_test:
        print("Running test data...")
        if cfg.task_name != "all":
            data_positive, data_negative = load_data_train_test(cfg, 
                                                                split="test",
                                                                task_name_test=cfg.task_name,
                                                                entity_types=cfg.entity_types_test,
                                                                entity_type=cfg.entity_type,
                                                                )

            generation_and_evaluation(cfg, model_base, 
                                    data_positive, data_negative,
                                    steering_training="training",
                                    split="test",
                                    entity_type=cfg.entity_type,
                                    task_name_test=cfg.task_name)

        # ################################# 3.2. TEST OTHER TASKS #################################she    
        test_on_other_tasks(cfg, model_base,  split="test")
