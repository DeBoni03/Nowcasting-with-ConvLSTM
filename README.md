# Nowcasting-with-ConvLSTM
# Spatiotemporal Deep Learning Sandbox: Prototyping Radar Nowcasting

This repository serves as the experimental proving ground and baseline validation for a larger spatiotemporal predictive modeling project. 

Before deploying complex, highly unbalanced meteorological arrays, it is crucial to validate the core mechanics of Convolutional LSTM (ConvLSTM) architectures on controlled environments. These notebooks document the preliminary testing phases, focusing on spatial feature extraction and temporal state propagation.
A draft of the final project is also presented ('NOWCASTING METEO.ipynb').

## Repository Contents

### 1. Moving MNIST Baseline (`MNIST GITHUB.ipynb`)
A foundational test to validate the spatiotemporal learning capabilities of the network. 
* **Objective:** Ensure the ConvLSTM layers can correctly learn and predict deterministic spatial translations and interactions over a sequence of frames.
* **Focus:** Architecture validation, vanishing gradient checks, and basic loss function behavior in a noise-free environment.

### 2. MeteoNet Alpha Test (`METEONET 1 GITHUB.ipynb`)
First contact with real-world meteorological radar reflectivity data.
* **Objective:** Transitioning from the deterministic MNIST environment to the highly stochastic, sparse nature of weather patterns.
* **Focus:** Data pipeline prototyping, handling continuous spatial variables, and assessing the "blurring" effect typical of standard regression losses (like MSE/MAE) when applied to fluid dynamics.

### 3. Full Nowcasting Architecture & Custom Loss (`NOWCASTING METEO.ipynb`)
The culmination of the preliminary experimental phases. This notebook introduces the complete spatiotemporal predictive framework, deploying a robust Encoder-Decoder ConvLSTM network designed to handle the highly unbalanced and stochastic nature of real-world precipitation data.

* **Objective:** Forecast meteorological radar reflectivity up to 30 minutes ahead while actively mitigating the spatial "double penalty" effect and addressing the sparsity of extreme weather events.

* **Focus & Key Implementations:**

  * **Custom OOP Data Generators:** Efficient out-of-core batch processing of large-scale MeteoNet .npz radar arrays using tf.keras.utils.Sequence, handling dynamic padding, spatial cropping, and temporal slicing.

  * **Advanced Multi-Threshold Loss:** A fully differentiable, custom-built loss function blending soft-Fractions Skill Score (FSS), soft-Critical Success Index (CSI), and Huber loss across multiple intensity thresholds (0.1, 1, 5, and 10 mm/h).

  * **Curriculum Learning Protocol:** A multi-stage training loop (Warm-up, Transition, Specialization) that dynamically adjusts the sigmoid binarization temperature and loss weights. This stabilizes initial spatial gradients before forcing the model to specialize in intense, rare rain events.

  * **Architecture Engineering:** Implementation of an Encoder-Decoder structure with Skip Connections and LayerNormalization, which preserves temporal state distributions better than standard Batch Normalization in recurrent spatial tasks.

  * **Rigorous Evaluation:** Comprehensive model validation using spatial metrics (SSIM, PSNR) and categorical meteorological indices (CSI, POD, FAR) across multiple lead times, concluding with a Wilcoxon signed-rank test to evaluate the statistical significance of performance differentials between base and regularized (Dropout) models.

---

## Hardware & Execution Environments

Training spatiotemporal deep learning models with high-dimensional sequence data (such as radar video frames) requires significant VRAM and computational throughput. 

The notebooks in this repository are designed and optimized for execution on cloud-based GPU accelerators. They have been developed and tested on:
* **Kaggle Notebooks:** Utilizing Tesla P100 / T4 x2 accelerators with XLA (Accelerated Linear Algebra) compilation enabled for fast gradient computation.
* **Google Colab:** Fully compatible with Colab GPU runtimes for efficient batch processing and memory management.

---

## Work In Progress: The Full Nowcasting Architecture

The code in this repository represents the stepping stones for a comprehensive precipitation nowcasting model currently in active development. 

## Stack
* **Language:** Python
* **Deep Learning:** TensorFlow, Keras
* **Data Manipulation:** NumPy, Pandas
