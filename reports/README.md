# 📊 Reports & Diagnostic Figures

This directory stores evaluation plots, confusion matrices, and Grad-CAM explainability heatmaps generated during model testing:

- `confusion_matrix.png`: Breakdown of True Positives, False Positives, True Negatives, False Negatives.
- `roc_curve.png`: Receiver Operating Characteristic (ROC) curve and Area Under the Curve (AUC).
- `gradcam_vhl_explanation.png`: Visual heatmap highlighting clear cell cytoplasm and vascular morphology.

> **Note:** These figures are automatically generated when running `python main.py --mode eval` or completing the Google Colab notebook (`notebooks/VHL_Histopathology_Colab.ipynb`).

### Experimental Context

The figures in this directory were generated using a proof-of-concept experiment based on 80 synthetic H&E-like image patches (40 VHL_WildType and 40 VHL_Mutant).

The model achieved 100% accuracy and an ROC-AUC of 1.00 on a test set of 17 synthetic samples.

**Scientific limitation:** These results demonstrate the technical functionality of the classification pipeline, not clinical performance or validated VHL mutation detection in real patient tissue samples.
