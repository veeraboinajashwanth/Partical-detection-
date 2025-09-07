Particle Detection at Varying RPMs

This project focuses on particle detection and image matching in rotary drum experiments under different RPM conditions. The goal is to analyze particle behavior, positions, and distribution patterns using deep learning and computer vision techniques.

Key Features

CNN-based Image Matching – Utilized ResNet-based feature extraction to learn particle distribution.

Dimensionality Reduction – Applied PCA and autoencoders to compress features while preserving structural information.

Similarity Matching – Implemented cosine similarity and graph-based methods to match camera images with reference simulation datasets.

3D Particle Estimation – Extended analysis to predict particle positions (X, Y, Z), velocity, and torque from 2D images.

Multiple RPM Datasets – Evaluated on datasets recorded at 27, 36, and 45 RPM for robust performance.

Dataset Description

The project uses three main datasets containing image sequences of particle behavior inside a rotary drum at different speeds:

RGBVid_27.mat → Contains images captured at 27 RPM.

RGBVid_36.mat → Contains images captured at 36 RPM.

RGBVid_45.mat → Contains images captured at 45 RPM.

Each dataset consists of thousands of high-resolution frames with 200–300 particles per image, where particles are red and white. These datasets are used for:

Training CNN and autoencoder models for feature extraction.

Matching images across different RPM conditions.

Studying how particle distribution and clustering vary with drum speed.

Additionally, the 27_RPM_Camera.mat dataset contains real camera images used as query inputs, which are matched against the reference datasets (27, 36, 45 RPM) to identify the closest simulation state.
