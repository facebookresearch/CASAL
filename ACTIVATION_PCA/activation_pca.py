# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import os
import math
from tqdm import tqdm
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px
from sklearn.decomposition import PCA
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import einops
from typing import List, Tuple, Callable
from jaxtyping import Float
from torch import Tensor
import pickle
import json
from scipy.stats import gaussian_kde
from scipy import interpolate




def get_contrastive_activation_pca_before_after(cfg, activations,
                                                 split="train",
                                                 steering_training="steering"):
    # 1. Get PCA and plot - now returns separate before/after figures
    fig_before, fig_after, activations_pca_before_all, activations_pca_after_all = get_pca_and_plot_before_after(
        cfg,
        activations["activations_positive_baseline"],
        activations["activations_positive_steer"],
        activations["activations_negative_baseline"],
        activations["activations_negative_steer"],
    )
    # 2. Save plots
    if steering_training == "steering":
        pca_path = os.path.join(cfg.save_path_steering, "pca")
    elif steering_training == "training":
        pca_path = os.path.join(cfg.save_path_training, "pca")
    if not os.path.exists(pca_path):
        os.makedirs(pca_path)
    
    # Save BEFORE plot
    fig_before.write_html(
        pca_path + os.sep + f"{cfg.model_name}_activation_{steering_training}_pca_{split}_before.html"
    )
    pio.write_image(
        fig_before,
        pca_path + os.sep + f"{cfg.model_name}_activation_{steering_training}_pca_{split}_before.pdf",
    )
    
    # Save AFTER plot
    fig_after.write_html(
        pca_path + os.sep + f"{cfg.model_name}_activation_{steering_training}_pca_{split}_after.html"
    )
    pio.write_image(
        fig_after,
        pca_path + os.sep + f"{cfg.model_name}_activation_{steering_training}_pca_{split}_after.pdf",
    )
    
    print(f"Separate BEFORE and AFTER PCA plots saved at {pca_path}...")
    return fig_before, fig_after


def get_pca_and_plot_contour_density(cfg, activations_positive, activations_negative):
    """
    Create contour density plots similar to the attached image showing smooth density distributions
    """
    activations_all: Float[Tensor, "n_layers n_samples d_model"] = np.concatenate(
        (activations_positive, activations_negative), axis=1
    )
    print("Activations shape:", activations_all.shape)
    print("Max:", np.max(activations_all))
    print("Min:", np.min(activations_all))
    print("Any NaN?", np.isnan(activations_all).any())
    print("Any Inf?", np.isinf(activations_all).any())

    n_data = activations_all.shape[1]
    n_contrastive_data = activations_negative.shape[1]
    n_layers = activations_negative.shape[0]
    contrastive_type = cfg.contrastive_type

    print(f"n_contrastive_data: {n_contrastive_data}")
    print(f"n_layers: {n_layers}")
    print(f"contrastive_type: {contrastive_type}")

    cols = 7
    rows = math.ceil(n_layers / cols)
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=[f"layer {n}" for n in range(n_layers)]
    )
    n_components = 2  # Use 2D for contour plots
    pca = PCA(n_components=n_components)
    
    # Define colors for different categories
    colors = {
        contrastive_type[0]: 'teal',
        contrastive_type[1]: 'palevioletred'
    }
    
    for row in range(rows):
        for ll, layer in enumerate(range(row * cols, row * cols + cols)):
            if layer < n_layers:
                activations_pca = pca.fit_transform(
                    activations_all[layer, :, :]
                )
                
                # Split data back into positive and negative
                pca_positive = activations_pca[:n_contrastive_data, :]
                pca_negative = activations_pca[n_contrastive_data:, :]
                
                # Create contour plots for each category
                datasets = {
                    contrastive_type[0]: pca_positive,
                    contrastive_type[1]: pca_negative
                }
                
                for category, data in datasets.items():
                    if len(data) > 5:  # Need minimum points for KDE
                        try:
                            # Create kernel density estimation
                            kde = gaussian_kde(data.T)
                            
                            # Create grid for contour
                            x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
                            y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
                            
                            # Create denser grid for smoother contours
                            x_grid = np.linspace(x_min, x_max, 100)
                            y_grid = np.linspace(y_min, y_max, 100)
                            X, Y = np.meshgrid(x_grid, y_grid)
                            
                            # Evaluate KDE on grid
                            positions = np.vstack([X.ravel(), Y.ravel()])
                            Z = kde(positions).T
                            Z = Z.reshape(X.shape)
                            
                            # Add filled contour plot
                            fig.add_trace(
                                go.Contour(
                                    x=x_grid,
                                    y=y_grid,
                                    z=Z,
                                    colorscale=[[0, 'rgba(255,255,255,0)'], [1, colors[category]]],
                                    opacity=0.6,
                                    showscale=False,
                                    contours=dict(
                                        coloring='fill',
                                        showlabels=False,
                                        start=Z.min(),
                                        end=Z.max(),
                                        size=(Z.max() - Z.min()) / 10
                                    ),
                                    line=dict(width=0),
                                    name=category,
                                    showlegend=False,
                                    hoverinfo='skip'
                                ),
                                row=row + 1,
                                col=ll + 1,
                            )
                            
                            # Add contour lines
                            fig.add_trace(
                                go.Contour(
                                    x=x_grid,
                                    y=y_grid,
                                    z=Z,
                                    mode='lines',
                                    line=dict(color=colors[category], width=1.5),
                                    showscale=False,
                                    contours=dict(
                                        coloring='lines',
                                        showlabels=False,
                                        start=Z.min() + (Z.max() - Z.min()) * 0.1,
                                        end=Z.max(),
                                        size=(Z.max() - Z.min()) / 8
                                    ),
                                    name=category,
                                    showlegend=False,
                                    hoverinfo='skip'
                                ),
                                row=row + 1,
                                col=ll + 1,
                            )
                            
                        except Exception as e:
                            print(f"Could not create contour for {category} in layer {layer}: {e}")
                            # Fallback to scatter plot
                            fig.add_trace(
                                go.Scatter(
                                    x=data[:, 0],
                                    y=data[:, 1],
                                    mode="markers",
                                    name=category,
                                    showlegend=False,
                                    marker=dict(
                                        size=3,
                                        color=colors[category],
                                        opacity=0.6
                                    ),
                                ),
                                row=row + 1,
                                col=ll + 1,
                            )

    # Add legend traces
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=8,
                color=colors[contrastive_type[0]],
            ),
            name=contrastive_type[0],
        ),
        row=row + 1,
        col=ll + 1,
    )

    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                size=8,
                color=colors[contrastive_type[1]],
            ),
            name=contrastive_type[1],
        ),
        row=row + 1,
        col=ll + 1,
    )

    fig.update_layout(
        height=rows * 250,
        width=cols * 200 + 50,
        title=dict(
            text=f"{cfg.model_name} - Contour Density Plot",
            font=dict(size=40),
        ),
        showlegend=True
    )
    
    # Remove axis labels, ticks and update subplot title font size
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="")
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="")
    fig.update_annotations(font_size=10)
    
    print("Contour Density PCA Generated...")
    return fig


def get_contrastive_activation_pca_contour(cfg, activations, 
                                          split="train",
                                          baseline_steering_training="steering"):
    """
    Create and save contour density PCA plots
    """
    # 1. Get PCA contour plot
    fig = get_pca_and_plot_contour_density(
        cfg,
        activations["activations_positive"].squeeze().to(torch.float32).detach().cpu().numpy(),
        activations["activations_negative"].squeeze().to(torch.float32).detach().cpu().numpy(),
    )

    # 2. Save plot
    if baseline_steering_training == "steering":
        pca_path = os.path.join(cfg.save_path_steering, "pca")
    elif baseline_steering_training == "training":
        pca_path = os.path.join(cfg.save_path_training, "pca")  
    elif baseline_steering_training == "baseline":
        pca_path = os.path.join(cfg.save_path_baseline, "pca")
    if not os.path.exists(pca_path):
        os.makedirs(pca_path)
    fig.write_html(
        pca_path + os.sep + f"{cfg.model_name}_pca_contour_{split}.html"
    )
    pio.write_image(
        fig,
        pca_path + os.sep + f"{cfg.model_name}_pca_contour_{split}.pdf",
    )
    print(f"Contour PCA Saved at {pca_path}...")
    return fig


def get_contrastive_activation_pca(cfg, activations, 
                                   split="train",
                                   baseline_steering_training="steering",
                                   ):
    
    # 1. Get PCA and plot
    fig, _ = get_pca_and_plot(
        cfg,
        activations["activations_positive"].squeeze().to(torch.float32).detach().cpu().numpy(),
        activations["activations_negative"].squeeze().to(torch.float32).detach().cpu().numpy(),
    )



    # 2. Save plot
    if baseline_steering_training == "steering":
        pca_path = os.path.join(cfg.save_path_steering, "pca")
    elif baseline_steering_training == "training":
        pca_path = os.path.join(cfg.save_path_training, "pca")  
    elif baseline_steering_training == "baseline":
        pca_path = os.path.join(cfg.save_path_baseline, "pca")
    if not os.path.exists(pca_path):
        os.makedirs(pca_path)
    fig.write_html(
        pca_path + os.sep + f"{cfg.model_name}_pca_{split}.html"
    )
    pio.write_image(
        fig,
        pca_path + os.sep + f"{cfg.model_name}_pca_{split}.pdf",
    )
    print(f"PCA Saved at {pca_path}...")
    return fig


def get_pca_and_plot(cfg, activations_positive, activations_negative):


  
    activations_all: Float[Tensor, "n_layers n_samples   d_model"] = np.concatenate(
        (activations_positive, activations_negative), axis=1
    )
    print("Activations shape:", activations_all.shape)
    print("Max:", np.max(activations_all))
    print("Min:", np.min(activations_all))
    print("Any NaN?", np.isnan(activations_all).any())
    print("Any Inf?", np.isinf(activations_all).any())
    # normalizing activations before PCA
    # activations_all = (activations_all - np.mean(activations_all)) / (np.std(activations_all) + 1e-8)

    n_data = activations_all.shape[1]
    n_contrastive_data = activations_negative.shape[1]
    n_layers = activations_negative.shape[0]
    contrastive_type = cfg.contrastive_type


    print(f"n_contrastive_data: {n_contrastive_data}")
    print(f"n_layers: {n_layers}")
    print(f"contrastive_type: {contrastive_type}")

    hovertext1 = np.arange(n_contrastive_data)
    hovertext2 = np.arange(n_contrastive_data)
    hovertext = hovertext1 + hovertext2
    hovertext = [str(num) for num in hovertext]

    cols = 7
    rows = math.ceil(n_layers / cols)
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=[f"layer {n}" for n in range(n_layers)]
    )
    n_components = 3
    pca = PCA(n_components=n_components)
    activations_pca_all = np.zeros((n_layers, n_data, n_components))
    for row in range(rows):
        for ll, layer in enumerate(range(row * cols, row * cols + cols)):
            # print(f'layer{layer}')
            if layer < n_layers:
                activations_pca = pca.fit_transform(
                    activations_all[layer, :, :]
                )
                activations_pca_all[layer, :, :] = activations_pca
                df = {}
                df["pca0"] = activations_pca[:, 0]
                df["pca1"] = activations_pca[:, 1]
                df["pca2"] = activations_pca[:, 2]

                fig.add_trace(
                    go.Scatter(
                        x=df["pca0"][:n_contrastive_data],
                        y=df["pca1"][:n_contrastive_data],
                        # z=df['pca2'][:n_contrastive_data],
                        mode="markers",
                        name=contrastive_type[0],
                        showlegend=False,
                        marker=dict(
                            size=4,
                            line=dict(width=1, color="darkslategrey"),
                            color="teal",
                        ),
                        text=contrastive_type[0],
                        hovertext=hovertext,  # This is the hover label
                        hoverinfo='text'   # Ensures only hovertext is shown
                    ),
                    row=row + 1,
                    col=ll + 1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=df["pca0"][n_contrastive_data:],
                        y=df["pca1"][n_contrastive_data:],
                        # z=df['pca2'][n_contrastive_data:],
                        mode="markers",
                        name=contrastive_type[1],
                        showlegend=False,
                        marker=dict(
                            size=4,
                            line=dict(width=1, color="darkslategrey"),
                            color="palevioletred",
                        ),
                        text=contrastive_type[1],
                        hovertext=hovertext,  # This is the hover label
                        hoverinfo='text' 
                    ),
                    row=row + 1,
                    col=ll + 1,
                )
    # legend
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            # z=[None],
            mode="markers",
            marker=dict(
                size=5,
                line=dict(width=1, color="darkslategrey"),
            ),
            name=f"{contrastive_type[0]}",
            marker_color="teal",
        ),
        row=row + 1,
        col=ll + 1,
    )

    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            # z=[None],
            mode="markers",
            marker=dict(
                size=5,
                line=dict(width=1, color="darkslategrey"),
            ),
            name=f"{contrastive_type[1]}",
            marker_color="palevioletred",
        ),
        row=row + 1,
        col=ll + 1,
    )

 
    fig.update_layout(
        height=rows * 250,
        width=cols * 200 + 50,
    )

    fig.update_layout(
        title=dict(
            text=cfg.model_name,
            font=dict(size=40),
        )
    )
    
    # Remove axis labels, ticks and update subplot title font size
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="")
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="")
    fig.update_annotations(font_size=10)
    
    # fig.show()
    # fig.write_html('honest_lying_pca.html')
    print("PCA Generated...")
    return fig, activations_pca_all



def get_pca_and_plot_contour_density_before_after(cfg, activations_positive_baseline, activations_positive_steer,
                                                 activations_negative_baseline, activations_negative_steer):
    """
    Create contour density plots for before/after comparison
    """
    print(f"activations_positive:{activations_positive_steer.shape}")
    print(f"activations_negative:{activations_negative_steer.shape}")
    print(f"activations_positive_baseline:{activations_positive_baseline.shape}")
    print(f"activations_negative_baseline:{activations_negative_baseline.shape}")

    activations_all: Float[Tensor, "n_layers n_samples 1 d_model"] = np.concatenate(
        (activations_positive_steer, activations_negative_steer, 
         activations_positive_baseline, activations_negative_baseline), axis=1
    )
    print("Activations shape:", activations_all.shape)
    print("Max:", np.max(activations_all))
    print("Min:", np.min(activations_all))
    print("Any NaN?", np.isnan(activations_all).any())
    print("Any Inf?", np.isinf(activations_all).any())

    n_contrastive_data = activations_negative_steer.shape[1]
    n_layers = activations_negative_steer.shape[0]
    contrastive_type = cfg.contrastive_type

    print(f"n_contrastive_data: {n_contrastive_data}")
    print(f"n_layers: {n_layers}")
    print(f"contrastive_type: {contrastive_type}")

    cols = 7
    rows = math.ceil(n_layers / cols)
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=[f"layer {n}" for n in range(n_layers)]
    )
    n_components = 2  # Use 2D for contour plots
    pca = PCA(n_components=n_components)
    
    # Define colors and styles for different categories and time points
    colors = {
        f"{contrastive_type[0]}_after": 'teal',
        f"{contrastive_type[1]}_after": 'palevioletred',
        f"{contrastive_type[0]}_before": 'darkgreen',
        f"{contrastive_type[1]}_before": 'darkred'
    }
    
    activations_pca_all = np.zeros((n_layers, activations_all.shape[1], n_components))
    
    for row in range(rows):
        for ll, layer in enumerate(range(row * cols, row * cols + cols)):
            if layer < n_layers:
                activations_pca = pca.fit_transform(
                    np.squeeze(activations_all[layer, :, :])
                )
                activations_pca_all[layer, :, :] = activations_pca
                
                # Split data into different categories
                datasets = {
                    f"{contrastive_type[0]}_after": activations_pca[:n_contrastive_data, :],
                    f"{contrastive_type[1]}_after": activations_pca[n_contrastive_data:n_contrastive_data*2, :],
                    f"{contrastive_type[0]}_before": activations_pca[n_contrastive_data*2:n_contrastive_data*3, :],
                    f"{contrastive_type[1]}_before": activations_pca[n_contrastive_data*3:n_contrastive_data*4, :]
                }
                
                # Create contour plots for each category
                for category, data in datasets.items():
                    if len(data) > 5:  # Need minimum points for KDE
                        try:
                            # Create kernel density estimation
                            kde = gaussian_kde(data.T)
                            
                            # Create grid for contour
                            x_min, x_max = data[:, 0].min() - 0.5, data[:, 0].max() + 0.5
                            y_min, y_max = data[:, 1].min() - 0.5, data[:, 1].max() + 0.5
                            
                            # Create grid
                            x_grid = np.linspace(x_min, x_max, 80)
                            y_grid = np.linspace(y_min, y_max, 80)
                            X, Y = np.meshgrid(x_grid, y_grid)
                            
                            # Evaluate KDE on grid
                            positions = np.vstack([X.ravel(), Y.ravel()])
                            Z = kde(positions).T
                            Z = Z.reshape(X.shape)
                            
                            # Determine opacity and line style based on before/after
                            opacity = 0.4 if 'before' in category else 0.6
                            line_style = 'dash' if 'before' in category else 'solid'
                            
                            # Add filled contour plot
                            fig.add_trace(
                                go.Contour(
                                    x=x_grid,
                                    y=y_grid,
                                    z=Z,
                                    colorscale=[[0, 'rgba(255,255,255,0)'], [1, colors[category]]],
                                    opacity=opacity,
                                    showscale=False,
                                    contours=dict(
                                        coloring='fill',
                                        showlabels=False,
                                        start=Z.min(),
                                        end=Z.max(),
                                        size=(Z.max() - Z.min()) / 8
                                    ),
                                    line=dict(width=0),
                                    name=category,
                                    showlegend=False,
                                    hoverinfo='skip'
                                ),
                                row=row + 1,
                                col=ll + 1,
                            )
                            
                            # Add contour lines
                            fig.add_trace(
                                go.Contour(
                                    x=x_grid,
                                    y=y_grid,
                                    z=Z,
                                    mode='lines',
                                    line=dict(
                                        color=colors[category], 
                                        width=1.5,
                                        dash=line_style
                                    ),
                                    showscale=False,
                                    contours=dict(
                                        coloring='lines',
                                        showlabels=False,
                                        start=Z.min() + (Z.max() - Z.min()) * 0.2,
                                        end=Z.max(),
                                        size=(Z.max() - Z.min()) / 6
                                    ),
                                    name=category,
                                    showlegend=False,
                                    hoverinfo='skip'
                                ),
                                row=row + 1,
                                col=ll + 1,
                            )
                            
                        except Exception as e:
                            print(f"Could not create contour for {category} in layer {layer}: {e}")

    # Add legend traces
    for category, color in colors.items():
        line_style = 'dash' if 'before' in category else 'solid'
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines+markers",
                line=dict(color=color, width=3, dash=line_style),
                marker=dict(size=8, color=color),
                name=category.replace('_', ' ').title(),
            ),
            row=row + 1,
            col=ll + 1,
        )

    subplot_size = 250
    fig.update_layout(
        height=rows * subplot_size,
        width=cols * subplot_size,
        title=dict(
            text=f"{cfg.model_name} - Before/After Contour Density",
            font=dict(size=10),
        ),
        showlegend=True
    )
    
    # Remove axis labels, ticks and update subplot title font size
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="")
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="", scaleanchor="x", scaleratio=1)
    fig.update_annotations(font_size=10)
    
    print("Contour Density Before/After PCA Generated...")
    return fig, activations_pca_all


def get_contrastive_activation_pca_contour_before_after(cfg, activations,
                                                       split="train",
                                                       steering_training="steering"):
    """
    Create and save contour density PCA plots for before/after comparison
    """
    # 1. Get PCA contour plot
    fig, activations_pca_all = get_pca_and_plot_contour_density_before_after(
        cfg,
        activations["activations_positive_baseline"],
        activations["activations_positive_steer"],
        activations["activations_negative_baseline"],
        activations["activations_negative_steer"],
    )
    
    # 2. Save plot
    if steering_training == "steering":
        pca_path = os.path.join(cfg.save_path_steering, "pca")
    elif steering_training == "training":
        pca_path = os.path.join(cfg.save_path_training, "pca")
    if not os.path.exists(pca_path):
        os.makedirs(pca_path)
    fig.write_html(
        pca_path + os.sep + f"activation_{steering_training}_pca_contour_{split}_before_after.html"
    )
    pio.write_image(
        fig,
        pca_path + os.sep + f"activation_{steering_training}_pca_contour_{split}_before_after.pdf",
    )
    print(f"Contour PCA Before/After Saved at {pca_path}...")
    return fig


def get_pca_and_plot_before_after(cfg, activations_positive_baseline, activations_positive_steer,
                                  activations_negative_baseline, activations_negative_steer,):


    print(f"activations_positive:{activations_positive_steer.shape}")
    print(f"activations_negative:{activations_negative_steer.shape}")
    print(f"activations_positive_baseline:{activations_positive_baseline.shape}")
    print(f"activations_negative_baseline:{activations_negative_baseline.shape}")

    # Create separate activations for before and after
    activations_before: Float[Tensor, "n_layers n_samples 1  d_model"] = np.concatenate(
        (activations_positive_baseline, activations_negative_baseline), axis=1
    )
    activations_after: Float[Tensor, "n_layers n_samples 1  d_model"] = np.concatenate(
        (activations_positive_steer, activations_negative_steer), axis=1
    )
    
    print("Before Activations shape:", activations_before.shape)
    print("After Activations shape:", activations_after.shape)
    print("Max:", np.max(activations_after))
    print("Min:", np.min(activations_after))
    print("Any NaN?", np.isnan(activations_after).any())
    print("Any Inf?", np.isinf(activations_after).any())

    n_contrastive_data = activations_negative_steer.shape[1]
    n_layers = activations_negative_steer.shape[0]
    contrastive_type = cfg.contrastive_type

    print(f"n_contrastive_data: {n_contrastive_data}")
    print(f"n_layers: {n_layers}")
    print(f"contrastive_type: {contrastive_type}")

    hovertext = np.arange(n_contrastive_data)
    hovertext = [str(num) for num in hovertext]

    cols = 7
    rows = math.ceil(n_layers / cols)
    
    # Create BEFORE figure
    fig_before = make_subplots(
        rows=rows, cols=cols, subplot_titles=[f"layer {n}" for n in range(n_layers)]
    )
    
    # Create AFTER figure
    fig_after = make_subplots(
        rows=rows, cols=cols, subplot_titles=[f"layer {n}" for n in range(n_layers)]
    )
    
    n_components = 3
    marker_size = 2
    pca = PCA(n_components=n_components)
    
    activations_pca_before_all = np.zeros((n_layers, activations_before.shape[1], n_components))
    activations_pca_after_all = np.zeros((n_layers, activations_after.shape[1], n_components))
    
    for row in range(rows):
        for ll, layer in enumerate(range(row * cols, row * cols + cols)):
            if layer < n_layers:
                # Process BEFORE activations
                activations_pca_before = pca.fit_transform(
                    np.squeeze(activations_before[layer, :, :])
                )
                activations_pca_before_all[layer, :, :] = activations_pca_before
                df_before = {}
                df_before["pca0"] = activations_pca_before[:, 0]
                df_before["pca1"] = activations_pca_before[:, 1]
                df_before["pca2"] = activations_pca_before[:, 2]

                # Add traces to BEFORE figure
                fig_before.add_trace(
                    go.Scatter(
                        x=df_before["pca0"][:n_contrastive_data],
                        y=df_before["pca1"][:n_contrastive_data],
                        mode="markers",
                        name=contrastive_type[0],
                        showlegend=False,
                        marker=dict(
                            size=marker_size,
                            symbol='circle',
                            color="teal",
                            opacity=0.6,
                        ),
                        text=contrastive_type[0],
                        hovertext=hovertext,
                        hoverinfo='text'
                    ),
                    row=row + 1,
                    col=ll + 1,
                )
                fig_before.add_trace(
                    go.Scatter(
                        x=df_before["pca0"][n_contrastive_data:],
                        y=df_before["pca1"][n_contrastive_data:],
                        mode="markers",
                        name=contrastive_type[1],
                        showlegend=False,
                        marker=dict(
                            size=marker_size,
                            symbol='circle',
                            color="palevioletred",
                            opacity=0.6,
                        ),
                        text=contrastive_type[1],
                        hovertext=hovertext,
                        hoverinfo='text' 
                    ),
                    row=row + 1,
                    col=ll + 1,
                )

                # Process AFTER activations
                activations_pca_after = pca.fit_transform(
                    np.squeeze(activations_after[layer, :, :])
                )
                activations_pca_after_all[layer, :, :] = activations_pca_after
                df_after = {}
                df_after["pca0"] = activations_pca_after[:, 0]
                df_after["pca1"] = activations_pca_after[:, 1]
                df_after["pca2"] = activations_pca_after[:, 2]

                # Add traces to AFTER figure
                fig_after.add_trace(
                    go.Scatter(
                        x=df_after["pca0"][:n_contrastive_data],
                        y=df_after["pca1"][:n_contrastive_data],
                        mode="markers",
                        name=contrastive_type[0],
                        showlegend=False,
                        marker=dict(
                            size=marker_size,
                            symbol='circle',
                            color="teal",
                            opacity=0.6,
                        ),
                        text=contrastive_type[0],
                        hovertext=hovertext,
                        hoverinfo='text'
                    ),
                    row=row + 1,
                    col=ll + 1,
                )
                fig_after.add_trace(
                    go.Scatter(
                        x=df_after["pca0"][n_contrastive_data:],
                        y=df_after["pca1"][n_contrastive_data:],
                        mode="markers",
                        name=contrastive_type[1],
                        showlegend=False,
                        marker=dict(
                            size=marker_size,
                            symbol='circle',
                            color="palevioletred",
                            opacity=0.6,
                        ),
                        text=contrastive_type[1],
                        hovertext=hovertext,
                        hoverinfo='text' 
                    ),
                    row=row + 1,
                    col=ll + 1,
                )

    # Add legends to both figures
    for fig, title_suffix in [(fig_before, "BEFORE"), (fig_after, "AFTER")]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=5,
                    line=dict(width=0.5, color="darkslategrey"),
                ),
                name=f"{contrastive_type[0]}",
                marker_color="teal",
            ),
            row=row + 1,
            col=ll + 1,
        )

        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=5,
                    line=dict(width=0.5, color="darkslategrey"),
                ),
                name=f"{contrastive_type[1]}",
                marker_color="palevioletred",
            ),
            row=row + 1,
            col=ll + 1,
        )
 
        subplot_size = 250
        fig.update_layout(
            height=rows * subplot_size,
            width=cols * subplot_size,
            title=dict(
                text=f"{cfg.model_name} - {title_suffix}",
                font=dict(size=10),
            ),
            showlegend=False
        )
        
        # Remove axis labels, ticks and update subplot title font size
        fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="")
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, title_text="", scaleanchor="x", scaleratio=1)
        fig.update_annotations(font_size=10)
    
    print("Separate BEFORE and AFTER PCA plots generated...")
    return fig_before, fig_after, activations_pca_before_all, activations_pca_after_all