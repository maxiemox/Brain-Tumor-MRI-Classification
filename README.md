# Brain Tumor MRI Classification with Transfer Learning + Explainability

A deep learning project that classifies brain MRI scans into 4 categories — **glioma**, **meningioma**, **pituitary tumor**, and **no tumor** — using transfer learning, with visual explainability (Grad-CAM) and a live interactive demo (Gradio).

---

## 1. Project Overview

**Goal:** Build an image classifier that can look at a brain MRI scan and predict whether it shows a tumor (and which type), going beyond a simple "tutorial" project by adding:
- Data augmentation for better generalization
- A 2-stage transfer learning approach (frozen training → fine-tuning)
- Per-class evaluation (not just overall accuracy)
- **Grad-CAM heatmaps** — visualizing *where* the model is "looking" to make its decision
- A working **Gradio web demo** — upload an MRI, get prediction + confidence + heatmap

 **Achieved: 86.4%** overall accuracy.

---

## 2. Dataset

- **Source:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, by masoudnickparvar)
- **License:** CC BY 4.0
- **Size:** ~7,200 MRI images total
  - 5,600 training images
  - 1,600 testing images
- **Classes (4):** `glioma`, `meningioma`, `notumor`, `pituitary`
- **Structure:** Pre-split into `Training/` and `Testing/` folders, each containing one subfolder per class. The folder name is the label — no manual labeling required.

---

## 3. Approach & Algorithm

### Why transfer learning?
Training a CNN from scratch needs huge amounts of data and compute. Instead, we reused **EfficientNetB0**, a model already pretrained on ImageNet (millions of general images), which has already learned to recognize edges, textures, and shapes. We only trained a small classifier on top, then later let the model gently adapt its deeper layers specifically to MRI scans.

### Model architecture
```
Input (224x224x3)
   → Data Augmentation (random flip, rotation, zoom)
   → EfficientNet preprocessing
   → EfficientNetB0 (pretrained on ImageNet, base)
   → Global Average Pooling
   → Dropout (0.3)
   → Dense (4 units, softmax)  →  Output: probability per class
```

### Data pipeline
- All images resized to **224×224** pixels (required input size for EfficientNetB0)
- Batched in groups of **32**
- **Data augmentation** (random horizontal flip, ±10% rotation, ±10% zoom) applied only during training — helps the model generalize instead of memorizing exact images

### Training — Stage 1: Frozen base
- EfficientNetB0's pretrained layers were **frozen** (not trainable)
- Only the new classifier head (5,124 parameters) was trained
- Optimizer: Adam, learning rate `1e-3`
- 10 epochs
- **Result:** ~75–82% validation accuracy — solid, but below target

### Training — Stage 2: Fine-tuning
- Unfroze the **last 20 layers** of EfficientNetB0 (the more specialized, complex-pattern layers — early layers stayed frozen since they capture generic edges/textures)
- This made **1.36M parameters trainable** (up from 5,124)
- Learning rate dropped 100x to `1e-5` — critical when fine-tuning pretrained weights, to avoid destroying what the model already learned
- Ran in 3 rounds of 10 epochs each (30 epochs total) as accuracy kept climbing without plateauing:

| Stage | Val. Accuracy |
|---|---|
| Frozen training (10 epochs) | ~80% |
| Fine-tune round 1 (10 epochs) | ~83% |
| Fine-tune round 2 (10 epochs) | **86.4%** |

Training was stopped at this point — gains were diminishing (classic transfer learning curve), and pushing further risked overfitting for relatively small additional gains.

---

## 4. Results

**Overall test accuracy: 86%** (1,600 test images)

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| glioma | 0.93 | 0.71 | 0.81 |
| meningioma | 0.83 | 0.77 | 0.80 |
| notumor | 0.89 | 0.99 | 0.94 |
| pituitary | 0.82 | 0.99 | 0.90 |

### Key findings
- **`notumor` and `pituitary` are excellent** (99% recall each) — the model almost never misses these.
- **`glioma` is the weak point** (71% recall) — many gliomas were misclassified as meningioma or pituitary.
- **`meningioma` also gets confused with pituitary** to a lesser extent.

### Why this happens (confirmed via Grad-CAM)
Grad-CAM heatmaps showed the model is consistently focusing on the correct brain region — it is **not** getting distracted by irrelevant parts of the image. The confusion is a genuine visual similarity issue: certain gliomas have a compact, rounded mass shape on MRI that closely resembles the typical appearance of meningiomas or pituitary tumors. This is a known difficulty even for human readers in ambiguous cases, not a flaw in the data pipeline or model setup.

**Clinical framing:** in a real diagnostic context, missing a glioma (mistaking it for something else) is the more serious type of error, since gliomas can be more aggressive. This is flagged here as an explicit, honest limitation rather than glossed over.

---

## 5. Explainability — Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) answers the question: **"Which pixels in this image most influenced the model's decision?"**

**How it works (plain terms):** it traces backward from the predicted class through the network to see which spatial regions of the last convolutional layer had the most influence on that specific prediction, then overlays that as a heatmap (red/yellow = high influence, blue = low).

**Why it matters here:** for a medical imaging model, an interpretable "this is *why* I think it's a tumor" answer is far more trustworthy and useful than a black-box label. It also gave a clear, evidence-backed explanation for *why* the model confuses glioma with other classes (see Results above), rather than just speculation.

---

## 6. Interactive Demo (Gradio)

A live web interface was built where a user can:
1. Upload any brain MRI scan
2. Get the predicted class
3. See a confidence breakdown across all 4 classes
4. See the Grad-CAM heatmap overlaid on the scan, showing what the model focused on

Built with `gr.Interface`, launched via `demo.launch(debug=True)` inside Google Colab, producing a temporary public `gradio.live` link for sharing/testing.

> Note: Gradio's free tunnel link is temporary — it goes offline once the Colab cell stops running. For a permanent demo, this would need to be deployed (e.g. Hugging Face Spaces).

---

## 7. Tech Stack

| Component | Tool |
|---|---|
| Language | Python |
| Deep learning framework | TensorFlow / Keras |
| Base model | EfficientNetB0 (pretrained on ImageNet) |
| Explainability | Grad-CAM (custom implementation) |
| Demo / UI | Gradio |
| Evaluation | scikit-learn (confusion matrix, classification report) |
| Environment | Google Colab (free T4 GPU) |
| Dataset source | Kaggle |

---

## 8. How to Reproduce

1. Open the notebook in Google Colab, set runtime to **T4 GPU** (`Runtime → Change runtime type`)
2. Install dependencies:
   ```
   pip install kaggle tensorflow tensorflow-hub grad-cam gradio
   ```
3. Authenticate with Kaggle (API token) and download the dataset:
   ```
   kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p /content/data --unzip
   ```
4. Run the notebook cells in order:
   - Data loading & augmentation
   - Model build (EfficientNetB0 transfer learning)
   - Stage 1 training (frozen base)
   - Stage 2 fine-tuning (unfreeze last 20 layers, lower learning rate)
   - Evaluation (confusion matrix + classification report)
   - Grad-CAM heatmap generation
   - Gradio demo launch

---

## 9. Limitations & Future Work

- **Glioma/meningioma confusion** is the main weakness — could potentially be improved with:
  - Class weighting to give glioma more importance during training
  - A different/larger backbone (e.g. ResNet50, EfficientNetB3) for comparison
  - More aggressive or medically-informed augmentation
  - Ensembling multiple models
- **Demo is not permanently hosted** — would need deployment (e.g. Hugging Face Spaces, a small cloud VM) for long-term public access.
- **Not a clinical tool** — this project is for educational/portfolio purposes only and is not validated for real diagnostic use.

---

## 10. Acknowledgements

- Dataset: [masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle (CC BY 4.0)
- Base model: EfficientNetB0, pretrained on ImageNet
