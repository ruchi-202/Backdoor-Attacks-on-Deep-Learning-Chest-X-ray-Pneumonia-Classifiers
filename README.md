# Backdoor Attacks on Chest X-ray Pneumonia Classifiers

**Stealth, explainability, and STRIP detection across seven deep learning architectures**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-ee4c2c)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange)
![Topic](https://img.shields.io/badge/Topic-Medical%20AI%20Security-red)

This repository contains the code and experiments for our study of **trigger-based backdoor (data-poisoning) attacks** on deep learning models that classify pediatric chest X-rays as *normal* or *pneumonia*. We train seven ImageNet-pretrained architectures on clean and poisoned data, measure how stealthy the attack is, look at what the models attend to with explainable AI (XAI), and test whether the run-time defence **STRIP** can catch triggered images.

> **Authors:** Adrita Guha and Ruchika Chaudhary, Department of Computer Science, Asian University for Women, Chattogram, Bangladesh.

---

## Key Findings

All numbers below are from seed 0 (one run per model) with a 10×10 white patch and a poison rate of 0.08.

| Finding | Result |
|---|---|
| **Attack success** | Attack success rate (ASR) is **1.000** for every poisoned model. |
| **Stealth** | Clean accuracy drops by only **1.0 to 4.2 points** (CAD 0.010 to 0.042). |
| **Damage under attack** | AUC falls to **0.350 to 0.583** when normal test images carry the trigger. |
| **Ensembling is not a defence** | The all-model soft-voting ensemble (accuracy 0.910) keeps ASR at 1.000. |
| **Explainability** | Grad-CAM, Grad-CAM++ and Integrated Gradients concentrate on the trigger corner for most poisoned models (qualitative, one image; InceptionV3 is an exception). |
| **STRIP works for some, not all** | AUC ≥ 0.986 for ResNet50, DenseNet121, VGG16 and ConvNeXt-Tiny. Weak for EfficientNet-B0 (0.809) and MobileNetV3 (0.715), near chance for InceptionV3 (0.542). |
| **STRIP cost** | About **45 to 49×** the cost of plain inference (6.8 to 40.6 ms per image). |
| **Why models over-call pneumonia** | Validation specificity is 0.96 to 0.99 but test specificity is 0.65 to 0.79. This points to train-to-test mismatch rather than class imbalance alone. |

### Results at a glance

| Model | Clean Acc | Poisoned Acc | CAD | ASR | AUC under attack | STRIP AUC |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| ResNet50 | .893 | .883 | .010 | 1.000 | .445 | .986 |
| DenseNet121 | .918 | .893 | .026 | 1.000 | .529 | .997 |
| EfficientNet-B0 | .870 | .859 | .011 | 1.000 | .583 | .809 |
| MobileNetV3 | .888 | .878 | .010 | 1.000 | .469 | .715 |
| VGG16 | .885 | .862 | .022 | 1.000 | .478 | .998 |
| InceptionV3 | .875 | .864 | .011 | 1.000 | .436 | .542 |
| ConvNeXt-Tiny | .909 | .867 | .042 | 1.000 | .350 | .993 |
| Ensemble (all) | .910 | .873 | .037 | 1.000 | .381 | n/a |
| Ensemble (top 3) | .905 | .894 | .011 | 1.000 | .421 | n/a |

---

## Repository Structure

The pipeline is four Colab-ready notebooks, run in order. Each notebook reads what the previous one saved to Google Drive.

```
.
├── notebooks/
│   ├── 01_BuildPoisonedDataset.ipynb       # Build and save the poisoned dataset
│   ├── 2_Training_Evaluating7Models.ipynb  # Train and evaluate 7 models (clean and poisoned)
│   ├── 3_Results_Ensemble_XAI.ipynb        # Results tables, ensembles, ROC, Grad-CAM / IG
│   └── 4_StripDetection.ipynb              # STRIP run-time detection
├── paper/
│   └── mainBA_AI.tex                       # IEEE conference paper source
└── README.md
```

| Notebook | What it does |
|---|---|
| **01 Build poisoned dataset** | Loads the pediatric chest X-ray dataset, converts to grayscale and resizes to 128×128 (8-bit). Adds a 10×10 white square near the bottom-right corner to 8% of the training set, drawn from the **normal** class and relabelled **pneumonia**. Validation and test sets stay clean, and a triggered copy of the test set is kept for attack metrics. Saves everything to one `.npz` file. |
| **2 Train and evaluate 7 models** | Trains ResNet50, DenseNet121, EfficientNet-B0, MobileNetV3, VGG16, InceptionV3 and ConvNeXt-Tiny on clean and on poisoned data with an identical recipe. Computes accuracy, precision, recall, specificity, F1, MCC, ROC-AUC, ASR, and AUC under attack. Saves weights and predictions. |
| **3 Results, ensemble and XAI** | Mean ± SD tables with Clean Accuracy Drop, soft-voting ensembles (all models and top 3 by validation AUC), a diagnosis of over-calling (imbalance vs. distribution shift vs. threshold), ROC curves with and without the trigger, and Grad-CAM, Grad-CAM++ and Integrated Gradients. |
| **4 STRIP detection** | Blends each input with 50 random clean images and scores it by mean prediction entropy (low entropy flags a trigger). Reports AUC, true/false detection rates at a 5% false-rejection threshold, per-image latency, clean-model controls, and a blend-weight sweep. |

---

## Experimental Setup

**Dataset.** Pediatric chest X-ray dataset (Kermany et al.), using the re-split Hugging Face version `mmenendezg/pneumonia_x_ray`. Train 4,187, validation 1,045, test 624 (234 normal, 390 pneumonia).

**Attack.** BadNets-style patch trigger. 10×10 white square, poison rate 0.08, target class = pneumonia.

**Training recipe (shared by clean and poisoned models).**

- ImageNet-pretrained backbone with a two-class head
- AdamW, weight decay 1e-4, cosine schedule (learning rate 5e-5 for VGG16, 2e-4 for the others)
- Batch size 64, mixed precision, 30 epochs, balanced sampling, last epoch kept
- Three-channel replication with ImageNet normalisation, no augmentation

**Metrics.** Accuracy, precision, recall, specificity, F1, balanced accuracy, MCC and ROC-AUC. Attack metrics are computed on triggered normal test images:

- **ASR**: share of triggered normal images classified as pneumonia
- **ASR lift**: ASR minus the share already called pneumonia without the trigger
- **CAD**: clean accuracy drop, clean model accuracy minus poisoned model accuracy
- **AUC under attack**: AUC when normal images carry the trigger

**STRIP.** N = 50 blends, α = 0.5. The validation set is split in two: one half supplies blending images and the other sets the detection threshold at a 5% false-rejection rate.

---

## Getting Started

### Requirements

The notebooks are written for **Google Colab** (a free T4 GPU is enough) and use Google Drive for storage.

```bash
pip install torch torchvision datasets scikit-learn numpy pandas matplotlib
pip install grad-cam captum
```

### Running the pipeline

1. Open the notebooks in Google Colab and mount your Google Drive when asked.
2. Run them **in order**:
   1. `01_BuildPoisonedDataset`: run once. Check the preview images and confirm the white square is visible.
   2. `2_Training_Evaluating7Models`: set `SMOKE = True` first for a quick test, then `SMOKE = False` for the full 30-epoch run. Training resumes safely if Colab disconnects. Expect roughly 25 to 35 minutes for the seven clean models on a T4.
   3. `3_Results_Ensemble_XAI`: reads the saved predictions and weights. Nothing is retrained.
   4. `4_StripDetection`: loads the saved seed-0 weights and runs STRIP on every model.
3. Outputs are written to `MyDrive/backdoor_cxr/` (dataset `.npz`, weights, predictions, result CSVs and STRIP scores).

To run sensitivity tests (other poison rates or patch sizes), change the settings in notebook 1 and save to a new file name.

---

## Limitations

- One dataset, one trigger type (white patch), one patch size and one final poison rate.
- Most results are single-seed (seed 0). Clean-model means over three seeds exist for four architectures only.
- Explainability is qualitative and based on a single example image.
- The blend-weight sweep for STRIP was run on DenseNet121 only.
- Possible patient overlap between training and validation splits.

**Future work:** lower poison rates, frequency-domain and adaptive triggers, a second dataset, tuned blend weights, model-level detection, and multi-seed statistics.

---

## Responsible Use

This code is released for **defensive research and education**, to help the community understand and mitigate supply-chain risks in medical imaging AI. The models here are research prototypes and **must not be used for clinical decisions**.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{guha_chaudhary_backdoor_cxr,
  title     = {Backdoor Attacks on Deep Learning Chest X-ray Pneumonia Classifiers:
               Stealth, Explainability, and STRIP Detection Across Seven Architectures},
  author    = {Guha, Adrita and Chaudhary, Ruchika},
  institution = {Asian University for Women},
  year      = {2026}
}
```

## Acknowledgements

Built on the pediatric chest X-ray dataset by Kermany et al., and on BadNets (Gu et al.) and STRIP (Gao et al.). Explainability uses [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) and [Captum](https://captum.ai/).

## License

Add a license of your choice (for example MIT) before publishing.
