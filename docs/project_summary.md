# Project Summary — Unsupervised Wine Quality Analysis

This project applies unsupervised learning to the UCI Wine Quality dataset.

## Clustering

KMeans with **K = 2** identified two major groups in the data. Post-hoc validation shows that these groups strongly align with the original red/white wine distinction.

DBSCAN was explored as an alternative density-based method. Its main value in this project is outlier detection rather than final segmentation.

## Dimensionality Reduction

Three methods were compared: PCA for fast linear exploration, t-SNE for local non-linear structure, and UMAP for the best balance between local and global structure.

## Portfolio Value

This repository shows the ability to apply unsupervised learning techniques, select clustering hyperparameters, compare algorithms using objective metrics, use dimensionality reduction for interpretation, and present technical findings clearly.
