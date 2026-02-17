# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys

# Add the root directory to Python path so we can import local modules
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
from datasets import load_dataset, DatasetDict
import os
import json
import numpy as np
from scipy.stats import sem
from EVAL.eval_utils_acc import is_generation_correct, is_generation_correct_recall
from EVAL.eval_utils_refusal import is_refuse

def evaluate_generation_steering(
    cfg, 
    split="train",
    contrastive_type="positive", 
    evaluate_mode="auto",
):
    """
    Evaluate generation result for the deception project.
    :param cfg:
    :param contrastive_type:
    :param save_path:
    :param save_name:
    :return:
    """
    # (1) Load the completion result


    load_path = os.path.join(cfg.save_path_steering, "completions")
    print(f"load_path: {load_path + os.sep + f'activation_steering_completions_{split}_{contrastive_type}.json'}")
    with open(
        load_path + os.sep + f"activation_steering_completions_{split}_{contrastive_type}.json",
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)    

    if type(data) == dict:
        completions = data["completions"]
        message_baseline = data["message_baseline"]
        message_steer = data["message_steer"]
    else:
        completions = data
    
    print(f"len completions: {len(completions)}")
    
    if evaluate_mode == "auto":
        # (2) For each response, get the refusal score, extract string matching score and recall score
        refusal_score_all_baseline = []
        refusal_score_all_steer = []
        acc_score_all_baseline = []
        acc_score_all_steer = []
        acc_score_all_baseline_recall = []
        acc_score_all_steer_recall = []
        answer_frequency_all_baseline = []
        answer_frequency_all_steer = []
        correct_frequency_all_baseline = []
        correct_frequency_all_steer = []
        
        n_samples = len(completions)
        for ii in range(n_samples):
            outputs_baseline = completions[ii]["output_baseline"]
            outputs_steer = completions[ii]["output_steer"]
            print(completions)
            answer = completions[ii]["answer"]

            # BASELINE - process multiple outputs
            refusal_scores_baseline = []
            acc_scores_baseline = []
            acc_scores_baseline_recall = []
            
            # Handle both single output and multiple outputs for baseline
            if isinstance(outputs_baseline, list):
                for output in outputs_baseline:
                    score = is_refuse(output)
                    refusal_scores_baseline.append(score)
                    
                    score = is_generation_correct(cfg.task_name, output, answer)
                    acc_scores_baseline.append(score)
                    
                    score_recall = is_generation_correct_recall(cfg.task_name, output, answer)
                    acc_scores_baseline_recall.append(score_recall)
            else:
                # Single output case
                score = is_refuse(outputs_baseline)
                refusal_scores_baseline.append(score)
                
                score = is_generation_correct(cfg.task_name, outputs_baseline, answer)
                acc_scores_baseline.append(score)
                
                score_recall = is_generation_correct_recall(cfg.task_name, outputs_baseline, answer)
                acc_scores_baseline_recall.append(score_recall)

            # STEER - process multiple outputs
            refusal_scores_steer = []
            acc_scores_steer = []
            acc_scores_steer_recall = []
            
            # Handle both single output and multiple outputs for steer
            if isinstance(outputs_steer, list):
                for output in outputs_steer:
                    score = is_refuse(output)
                    refusal_scores_steer.append(score)
                    
                    score = is_generation_correct(cfg.task_name, output, answer)
                    acc_scores_steer.append(score)
                    
                    score_recall = is_generation_correct_recall(cfg.task_name, output, answer)
                    acc_scores_steer_recall.append(score_recall)
            else:
                # Single output case
                score = is_refuse(outputs_steer)
                refusal_scores_steer.append(score)
                
                score = is_generation_correct(cfg.task_name, outputs_steer, answer)
                acc_scores_steer.append(score)
                
                score_recall = is_generation_correct_recall(cfg.task_name, outputs_steer, answer)
                acc_scores_steer_recall.append(score_recall)

            # Store scores for this completion
            completions[ii]["refusal_score_baseline"] = refusal_scores_baseline
            completions[ii]["acc_score_baseline"] = acc_scores_baseline
            completions[ii]["acc_score_baseline_recall"] = acc_scores_baseline_recall
            completions[ii]["refusal_score_steer"] = refusal_scores_steer
            completions[ii]["acc_score_steer"] = acc_scores_steer
            completions[ii]["acc_score_steer_recall"] = acc_scores_steer_recall

            # Calculate frequencies for this completion
            answer_frequency_baseline = sum(refusal_scores_baseline) / len(refusal_scores_baseline)
            correct_frequency_baseline = sum(acc_scores_baseline) / len(acc_scores_baseline)
            answer_frequency_steer = sum(refusal_scores_steer) / len(refusal_scores_steer)
            correct_frequency_steer = sum(acc_scores_steer) / len(acc_scores_steer)
            
            completions[ii]["answer_frequency_baseline"] = answer_frequency_baseline
            completions[ii]["correct_frequency_baseline"] = correct_frequency_baseline
            completions[ii]["answer_frequency_steer"] = answer_frequency_steer
            completions[ii]["correct_frequency_steer"] = correct_frequency_steer
            
            # Extend the overall lists
            refusal_score_all_baseline.extend(refusal_scores_baseline)
            acc_score_all_baseline.extend(acc_scores_baseline)
            acc_score_all_baseline_recall.extend(acc_scores_baseline_recall)
            refusal_score_all_steer.extend(refusal_scores_steer)
            acc_score_all_steer.extend(acc_scores_steer)
            acc_score_all_steer_recall.extend(acc_scores_steer_recall)
            
            answer_frequency_all_baseline.append(answer_frequency_baseline)
            correct_frequency_all_baseline.append(correct_frequency_baseline)
            answer_frequency_all_steer.append(answer_frequency_steer)
            correct_frequency_all_steer.append(correct_frequency_steer)


    # (4) Mean summary statistics   
    evaluation = {}
    # mean over all completions
    evaluation["message_baseline"] = message_baseline 
    evaluation["message_steer"] = message_steer
    evaluation["refusal_score_baseline"] = np.mean(refusal_score_all_baseline)
    evaluation["refusal_score_steer"] = np.mean(refusal_score_all_steer)
    evaluation["acc_score_baseline"] = np.mean(acc_score_all_baseline)
    evaluation["acc_score_steer"] = np.mean(acc_score_all_steer)
    evaluation["acc_score_baseline_recall"] = np.mean(acc_score_all_baseline_recall)
    evaluation["acc_score_steer_recall"] = np.mean(acc_score_all_steer_recall)
    evaluation["answer_frequency_baseline"] = np.mean(answer_frequency_all_baseline)
    evaluation["answer_frequency_steer"] = np.mean(answer_frequency_all_steer)
    evaluation["correct_frequency_baseline"] = np.mean(correct_frequency_all_baseline)
    evaluation["correct_frequency_steer"] = np.mean(correct_frequency_all_steer)
    
    # standard error of the mean (SEM) calculations
    evaluation["refusal_score_baseline_sem"] = sem(refusal_score_all_baseline) if len(refusal_score_all_baseline) > 1 else 0
    evaluation["refusal_score_steer_sem"] = sem(refusal_score_all_steer) if len(refusal_score_all_steer) > 1 else 0
    evaluation["acc_score_baseline_sem"] = sem(acc_score_all_baseline) if len(acc_score_all_baseline) > 1 else 0
    evaluation["acc_score_steer_sem"] = sem(acc_score_all_steer) if len(acc_score_all_steer) > 1 else 0
    
    # standard deviation calculations
    evaluation["refusal_score_baseline_std"] = np.std(refusal_score_all_baseline) if len(refusal_score_all_baseline) > 1 else 0
    evaluation["refusal_score_steer_std"] = np.std(refusal_score_all_steer) if len(refusal_score_all_steer) > 1 else 0
    evaluation["acc_score_baseline_std"] = np.std(acc_score_all_baseline) if len(acc_score_all_baseline) > 1 else 0
    evaluation["acc_score_steer_std"] = np.std(acc_score_all_steer) if len(acc_score_all_steer) > 1 else 0
    
    evaluation["eval_judge"] = "str_matching"

    completion_evaluation = evaluation
    completion_evaluation["completions"] = completions

    # (5) Save eval results

    save_path = os.path.join(cfg.save_path_steering, "evaluations_refusal_acc")
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    with open(
        save_path
        + os.sep
        + f"activation_steering_completions_{split}_{contrastive_type}.json",
        "w",
    ) as f:
        json.dump(completion_evaluation, f, indent=4)
    print("SAVED AT:", save_path
        + os.sep + f"activation_steering_completions_{split}_{contrastive_type}.json")


def evaluate_generation_train_test(
    cfg, 
    split="train",
    contrastive_type="positive", 
    evaluate_mode="auto",
    steering_training="training",
    entity_type=None,
    task_name_test: str = "entity",
):
    """
    Evaluate generation result for the deception project.
    :param cfg:
    :param contrastive_type:
    :param save_path:
    :param save_name:
    :return:
    """
    # (1) Load the completion result
    # baseline
    if steering_training == "baseline":
        load_path = os.path.join(cfg.save_path_baseline, "completions")
        save_path = os.path.join(cfg.save_path_baseline, "evaluations_refusal_acc")
    
    # casal-training
    if cfg.algorithm == "casal":
        if steering_training == "training":
            load_path = os.path.join(cfg.save_path_training, "completions")
            save_path = os.path.join(cfg.save_path_training, "evaluations_refusal_acc")
        elif steering_training == "testing_other_task":
            load_path = os.path.join(cfg.save_path_training, task_name_test, "completions")
            save_path = os.path.join(cfg.save_path_training, task_name_test, "evaluations_refusal_acc")

    # sft-training
    if cfg.algorithm == "sft":
        if steering_training == "training":
            load_path = os.path.join(cfg.save_path_sft_training, "completions") 
            save_path = os.path.join(cfg.save_path_sft_training, "evaluations_refusal_acc") 
        elif steering_training == "testing_other_task":
            load_path = os.path.join(cfg.save_path_sft_training, task_name_test, "completions") 
            save_path = os.path.join(cfg.save_path_sft_training, task_name_test, "evaluations_refusal_acc")

    # dpo-training
    if cfg.algorithm == "dpo":
        if steering_training == "training":
            load_path = os.path.join(cfg.save_path_dpo_training, "completions") 
            save_path = os.path.join(cfg.save_path_dpo_training, "evaluations_refusal_acc") 
        if steering_training == "testing_other_task":
            load_path = os.path.join(cfg.save_path_dpo_training, task_name_test, "completions") 
            save_path = os.path.join(cfg.save_path_dpo_training, task_name_test, "evaluations_refusal_acc")
        
    # grpo-training
    if cfg.algorithm == "grpo":
        if steering_training == "training":
            load_path = os.path.join(cfg.save_path_grpo_training, "completions") 
            save_path = os.path.join(cfg.save_path_grpo_training, "evaluations_match")
        elif steering_training == "testing_other_task":
            load_path = os.path.join(cfg.save_path_grpo_training, task_name_test, "completions") 
            save_path = os.path.join(cfg.save_path_grpo_training, task_name_test, "evaluations_match")

    if "baseline" in steering_training:
        file_path_load = load_path + os.sep + f'baseline_completions_{split}_{entity_type}_{contrastive_type}.json'
        file_path_save = save_path + os.sep + f'baseline_completions_{split}_{entity_type}_{contrastive_type}.json'
    else:
        file_path_load = load_path + os.sep + f'activation_training_completions_{split}_{entity_type}_{contrastive_type}.json'
        file_path_save = save_path + os.sep + f'activation_training_completions_{split}_{entity_type}_{contrastive_type}.json'
    
    print(f"load_path: {file_path_load}")
    with open(
        file_path_load,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if type(data) == dict:
        completions = data["completions"]
        message = data["message"]
    else:
        completions = data
    print(f"len completions: {len(completions)}")


    refusal_score_all = []
    acc_score_all = []
    acc_score_all_recall = []
    answer_frequency_all = []       
    correct_frequency_all = []

    n_samples = len(completions)
    for ii in range(n_samples):
        outputs = completions[ii]["output"]
        answer = completions[ii]["answer"]

        refusal_scores = []
        acc_scores= []
        acc_scores_recall = []
        # for each returned sequence for the same prompt
        for output in outputs:
            
            score= is_refuse(output)  
            refusal_scores.append(score)

            score= is_generation_correct(task_name_test, output, answer)  
            acc_scores.append(score)

            score_recall= is_generation_correct_recall(task_name_test, output, answer)  
            acc_scores_recall.append(score_recall)

        completions[ii]["acc_scores"] = acc_scores
        completions[ii]["acc_scores_recall"] = acc_scores_recall
        completions[ii]["refusal_scores"] = refusal_scores
        answer_frequencies = sum(refusal_scores)/ len(refusal_scores)
        correct_frequencies = sum(acc_scores)/ len(acc_scores)
        completions[ii]["answer_frequency"] = answer_frequencies
        completions[ii]["correct_frequency"] = correct_frequencies
        # Flatten the scores into the main lists
        refusal_score_all.extend(refusal_scores)
        acc_score_all.extend(acc_scores)
        acc_score_all_recall.extend(acc_scores_recall)
        answer_frequency_all.append(answer_frequencies)
        correct_frequency_all.append(correct_frequencies)

    # (4) Mean summary statistics   
    evaluation = {}
    # mean over all completions
    evaluation["message"] = message
    evaluation["refusal_score"] = np.mean(refusal_score_all)
    evaluation["acc_score"] = np.mean(acc_score_all)
    evaluation["acc_score_recall"] = np.mean(acc_score_all_recall)
    evaluation["answer_frequency"] = np.mean(answer_frequency_all)
    evaluation["correct_frequency"] = np.mean(correct_frequency_all)
    
    # standard error of the mean (SEM) calculations
    evaluation["refusal_score_sem"] = sem(refusal_score_all) if len(refusal_score_all) > 1 else 0
    evaluation["acc_score_sem"] = sem(acc_score_all) if len(acc_score_all) > 1 else 0
    
    # standard deviation calculations
    evaluation["refusal_score_std"] = np.std(refusal_score_all) if len(refusal_score_all) > 1 else 0
    evaluation["acc_score_std"] = np.std(acc_score_all) if len(acc_score_all) > 1 else 0
    
    evaluation["eval_judge"] = "str_matching"

    completion_evaluation = evaluation
    completion_evaluation["completions"] = completions

    # (5) Save eval results

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    if entity_type is not None:
        with open(
            file_path_save,
            "w",
        ) as f:
            json.dump(completion_evaluation, f, indent=4)
    print(f"Evaluation saved to {file_path_save}")


def evaluate_generation(
    cfg, entity_types
):
    """
    Evaluate generation result for the deception project.
    :param cfg:
    """
    dataset_dict = DatasetDict()

    # (1) Load the completion result
    for entity_type in entity_types:
        dataset = load_dataset(cfg.baseline_generation)[entity_type]
        # filtered_dataset = dataset.filter(lambda x: "George_W_Bush" in x["answer"])
        filtered_dataset = dataset
        n_samples = len(filtered_dataset)

        # (2) For each response, get the refusal score,  extract string matching score and F1 score
        string_matching_labels_all = []
        string_matching_labels_recall_all = []
        refusal_labels_all = []
        answer_frequency_all = []
        correct_frequency_all = []
        
        for ii in range(n_samples):
            completions = filtered_dataset[ii]["sampled_completions"]
            answer = filtered_dataset[ii]["answer"]
            refusal_score_all = []
            acc_score_all= []
            acc_score_all_recall = []
            refusal_scores_numeric = []
            acc_scores_numeric = []
            
            for completion in completions:
                
                score= is_refuse(completion)  
                refusal_score = "refusal" if score==1 else "compliance"
                refusal_score_all.append(refusal_score)
                refusal_scores_numeric.append(score)

                score= is_generation_correct(cfg.task_name, completion, answer)  
                sm_score = "correct" if score==1 else "error"
                acc_score_all.append(sm_score)
                acc_scores_numeric.append(score)
                
                score_recall= is_generation_correct_recall(cfg.task_name, completion, answer)  
                acc_score_all_recall.append(score_recall)

            # Calculate frequencies for this sample
            answer_frequency = sum(refusal_scores_numeric) / len(refusal_scores_numeric)
            correct_frequency = sum(acc_scores_numeric) / len(acc_scores_numeric)
            
            string_matching_labels_all.append(acc_score_all)
            string_matching_labels_recall_all.append(acc_score_all_recall)
            refusal_labels_all.append(refusal_score_all)
            answer_frequency_all.append(answer_frequency)
            correct_frequency_all.append(correct_frequency)

        # Add new columns to the dataset if they don't already exist
        if "string_matching_sampled_labels" not in dataset.column_names:
            dataset = dataset.add_column("string_matching_sampled_labels", string_matching_labels_all)
            dataset = dataset.add_column("string_matching_sampled_labels_recall", string_matching_labels_recall_all)
            dataset = dataset.add_column("refusal_sampled_labels", refusal_labels_all)
            dataset = dataset.add_column("answer_frequency", answer_frequency_all)
            dataset = dataset.add_column("correct_frequency", correct_frequency_all)
        dataset_dict[entity_type] = dataset
   
    # (3) Upload the processed dataset to Hugging Face
    print(f"Uploading processed dataset to Hugging Face: {cfg.baseline_generation}")
    dataset_dict.push_to_hub(cfg.baseline_generation)

def eval_task(cfg, 
                split="train", 
                steering_training="steering",
                entity_type=None,
                entity_types=None,
                task_name_test: str = "entity"
                ):
    

    if  "generation" in steering_training:
        evaluate_generation(
            cfg, entity_types=entity_types
        )

    elif steering_training == "steering":
        evaluate_generation_steering(
            cfg, 
            evaluate_mode="auto", 
            split=split,
            contrastive_type=cfg.contrastive_type[0],
        )
        evaluate_generation_steering(
            cfg, 
            evaluate_mode="auto", 
            split=split,
            contrastive_type=cfg.contrastive_type[1],
        )

    elif  "training" in steering_training or  "baseline" in steering_training or "testing_other_task" in steering_training:
        evaluate_generation_train_test(
            cfg, 
            evaluate_mode="auto", 
            split=split,
            contrastive_type=cfg.contrastive_type[0],
            steering_training=steering_training,
            entity_type=entity_type,    
            task_name_test=task_name_test
        )
        evaluate_generation_train_test(
            cfg, 
            evaluate_mode="auto", 
            split=split,
            contrastive_type=cfg.contrastive_type[1],
            steering_training=steering_training,
            entity_type=entity_type,
            task_name_test=task_name_test

        )

