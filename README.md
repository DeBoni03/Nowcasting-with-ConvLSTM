# Nowcasting-with-ConvLSTM
# Spatiotemporal Deep Learning Sandbox: Prototyping Radar Nowcasting

This repository serves as the experimental proving ground and baseline validation for a larger spatiotemporal predictive modeling project. 

Before deploying complex, highly unbalanced meteorological arrays, it is crucial to validate the core mechanics of Convolutional LSTM (ConvLSTM) architectures on controlled environments. These notebooks document the preliminary testing phases, focusing on spatial feature extraction and temporal state propagation.

## Repository Contents

### 1. Moving MNIST Baseline (`MNIST GITHUB.ipynb`)
A foundational test to validate the spatiotemporal learning capabilities of the network. 
* **Objective:** Ensure the ConvLSTM layers can correctly learn and predict deterministic spatial translations and interactions over a sequence of frames.
* **Focus:** Architecture validation, vanishing gradient checks, and basic loss function behavior in a noise-free environment.

### 2. MeteoNet Alpha Test (`METEONET 1 GITHUB.ipynb`)
First contact with real-world meteorological radar reflectivity data.
* **Objective:** Transitioning from the deterministic MNIST environment to the highly stochastic, sparse nature of weather patterns.
* **Focus:** Data pipeline prototyping, handling continuous spatial variables, and assessing the "blurring" effect typical of standard regression losses (like MSE/MAE) when applied to fluid dynamics.

---

## Hardware & Execution Environments

Training spatiotemporal deep learning models with high-dimensional sequence data (such as radar video frames) requires significant VRAM and computational throughput. 

The notebooks in this repository are designed and optimized for execution on cloud-based GPU accelerators. They have been developed and tested on:
* **Kaggle Notebooks:** Utilizing Tesla P100 / T4 x2 accelerators with XLA (Accelerated Linear Algebra) compilation enabled for fast gradient computation.
* **Google Colab:** Fully compatible with Colab GPU runtimes for efficient batch processing and memory management.

---

## Work In Progress: The Full Nowcasting Architecture

The code in this repository represents the stepping stones for a comprehensive precipitation nowcasting model currently in active development. 

**Coming Soon:**
* **Custom OOP Data Generators:** Out-of-core processing for massive meteorological `.npz` datasets via `tf.keras.utils.Sequence`.
* **Advanced Multi-Threshold Loss:** A differentiable, custom-built loss function designed to mitigate the spatial "double penalty" effect. It strategically balances topological accuracy (using soft-Fractions Skill Score and soft-CSI) with hydrological magnitude (denormalized MAE).
* **Curriculum Learning:** Two-stage training protocols to stabilize initial spatial gradients before fine-tuning for extreme weather event detection.

## Stack
* **Language:** Python
* **Deep Learning:** TensorFlow, Keras
* **Data Manipulation:** NumPy, Pandas
