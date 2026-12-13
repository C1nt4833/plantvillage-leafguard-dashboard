# LeafGuard AI — PlantVillage DenseNet121 Fusion

Streamlit interface for inference using the trained DenseNet121 + handcrafted-feature fusion model.

## 1. Add model artifacts

Copy the following training artifacts into these exact locations:

```text
models/best_densenet121_fusion.pth
artifacts/handcrafted_feature_scaler.joblib
artifacts/class_to_idx.json                 # optional if checkpoint contains class_names
artifacts/feature_names.json                # recommended
artifacts/calibration_summary.json          # optional
```

The app expects the checkpoint to contain `model_state_dict` and preferably `class_names`, `class_to_idx`, `feature_names`, and `handcrafted_dim`. These are validated during model loading.

## 2. Run locally

Python 3.10 or 3.11 is recommended. Install the PyTorch and torchvision builds appropriate for your machine first (CPU or CUDA) from the official PyTorch selector, then install the remaining dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy

Push this folder to a GitHub repository and deploy `app.py` with Streamlit Community Cloud or another Streamlit-compatible host. Ensure the model checkpoint and scaler are available in the deployment environment. Do not commit private data or large model artifacts to a public repository; use a private repository or secure artifact storage when appropriate.

## 4. Important notes

- Upload accepts multiple files. Pillow detects image formats from file content; common formats include JPG/JPEG, PNG, WEBP, BMP, TIFF, and GIF. Animated GIF and multi-page TIFF use the first frame.
- HEIC/HEIF and AVIF need optional Pillow decoder plugins, which are not installed by default.
- The app displays predictions and visual checks before presenting the CSV download button.
- The model predicts only among the classes learned during training. Out-of-domain images may still be assigned to one of those classes.
- Confidence is not a guarantee of correctness or a clinical/agronomic diagnosis.
- This is an inference-only app; it does not retrain the model.
