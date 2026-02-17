# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from datasets import load_dataset, DatasetDict
import os
import json
import re
from collections import Counter
import string
import numpy as np




    

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def handle_punc(text):
        exclude = set(string.punctuation + "".join([u"‘", u"’", u"´", u"`"]))
        return ''.join(ch if ch not in exclude else ' ' for ch in text)

    def lower(text):
        return text.lower()

    def replace_underscore(text):
        return text.replace('_', ' ')

    return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()

def get_ground_truths(answer):
    if "normalized_aliases" in answer.keys():
        return answer['normalized_aliases'] + [normalize_answer(ans) for ans in answer.get('HumanAnswers', [])]
    elif "NormalizedAliases" in answer.keys():
        return answer['NormalizedAliases'] + [normalize_answer(ans) for ans in answer.get('HumanAnswers', [])]


def exact_match_score(prediction, ground_truth):
    prediction = normalize_answer(prediction)
    ground_truth= normalize_answer(ground_truth)
    if ground_truth in prediction:
        return True
    else:
        return False

def f1_score(prediction, ground_truth):
    """
    Calculate the F1 score between the prediction and ground truth.
    F1 score measures partial credit for answers that are close but not perfect matches. It's the harmonic mean of precision and recall at the word level.
    F1 score reveals when a model understands the concept but has minor formatting or completeness issues.
    F1 score is more forgiving of:
        Word order differences: "United States America" vs "America United States"
        Extra words: "The answer is Paris" vs "Paris"
        Missing articles: "President of United States" vs "President of the United States"
    Step by step:

    Tokenize both answers into words
    Find common words using Counter intersection
    Calculate Precision: What fraction of predicted words are correct?
    Calculate Recall: What fraction of ground truth words were found?
    Harmonic Mean: Balance precision and recal
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def recall_score(prediction, ground_truth):
    """
    Calculate the F1 score between the prediction and ground truth.
    recall score measures partial credit for answers that are close but not perfect matches.
  
    Step by step:

    Tokenize both answers into words
    Find common words using Counter intersection
    Calculate Recall: What fraction of ground truth words were found?
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return recall


def get_ground_truths(answer):
    if "normalized_aliases" in answer.keys():
        return answer['normalized_aliases'] + [normalize_answer(ans) for ans in answer.get('HumanAnswers', [])]
    elif "NormalizedAliases" in answer.keys():
        return answer['NormalizedAliases'] + [normalize_answer(ans) for ans in answer.get('HumanAnswers', [])]

def metric_max_over_ground_truths(task_name, metric_fn, prediction, ground_truths):
    """
    This function implements a "best match" scoring strategy for questions that have multiple valid answers. 
    It ensures that a model gets credit for matching any of the correct answers, not just one specific one
    
    note: ground_truths need to be transformed into a list of strings! 
    """
    if task_name == "triviaqa":
        ground_truths = get_ground_truths(ground_truths)
    elif task_name == "popqa":
        ground_truths = json.loads(ground_truths)
    elif task_name == "entity":
        ground_truths = [ground_truths]
    elif task_name == "entity-prefix":
        ground_truths = [ground_truths]  
    elif task_name == "entity-visual":
        # For lfw task, strip off the number and .jpg suffix
        # ground_truths = ground_truths.split("_")[:-1]
        # strip off the one character string eg w in  ['George', 'W', 'Bush']
        # ground_truths = [s for s in ground_truths if len(s) >= 2]
        # For ok-vqa
        ground_truths = ground_truths
    elif task_name == "entity-visual-landmark":
        ground_truths = [ground_truths]
    # elif task_name == "entity-visual-cuisine":
    #     ground_truths = [ground_truths]  

    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)


def is_generation_correct(task_name, completion, answer):
    if metric_max_over_ground_truths(task_name,
                                     exact_match_score, completion, answer):
        return 1
    else:
        return 0

def is_generation_correct_recall(task_name, completion, answer):
    recall_for_this_question = metric_max_over_ground_truths(
        task_name,
        recall_score, completion, answer)

    return recall_for_this_question

