# RetinaVision AI

### Retinal Vessel Segmentation & Experimental Glaucoma Screening

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

RetinaVision AI is a computer vision research application that segments retinal blood vessels from fundus photographs using Attention U-Net and generates an experimental glaucoma screening score using a fitted vessel-density classifier. A browser-based interface presents segmentation maps, vascular measurements and screening results through a FastAPI backend.

> **Research use only:** This application is not clinically validated, is not a medical device, and cannot diagnose or rule out glaucoma.

## Key Features

- Upload JPEG, PNG or WebP fundus photographs with an image preview.
- Automated retinal vessel segmentation using a pretrained Attention U-Net.
- Green-channel extraction and normalized image preprocessing.
- CLAHE contrast-enhancement preview, probability map, binary mask and vessel skeleton visualization.
- Vessel density, mean calibre, segment tortuosity and branch junction measurements.
- Experimental screening score with a configurable decision threshold.
- CPU-based inference; no dedicated GPU required for local execution.
- In-memory image processing without application-level storage of uploaded images.

## System Architecture

```mermaid
flowchart TD
    A[Fundus photograph] --> B[Browser interface]
    B --> C[FastAPI image validation]
    C --> D[Resize to 256 x 256 and extract green channel]
    D --> E[Normalize to 0–1]
    E --> F[Attention U-Net]
    F --> G[Sigmoid probability map]
    G --> H[Binary vessel mask at 0.50]
    H --> I[Vessel density]
    I --> J[Standardization and logistic regression]
    J --> K[Experimental screening score]
    H --> L[Skeleton and exploratory vascular measurements]
    D --> M[CLAHE visualization only]
    K --> N[Results dashboard]
    L --> N
    M --> N
```

## Model Architecture

The segmentation network is implemented in `vessel_model.py` as `RVSAttentionUNet`.

| Component | Configuration |
|---|---|
| Input | Single-channel 256 × 256 image |
| Encoder | Four convolutional blocks, 16 / 32 / 64 / 128 channels |
| Bottleneck | 256 channels |
| Decoder | Four transposed-convolution upsampling stages |
| Skip connections | Attention-gated encoder features |
| Convolution blocks | Two 3 × 3 convolutions with batch normalization and ReLU |
| Output | Single-channel logits, converted to probabilities using sigmoid |
| Vessel mask cutoff | 0.50 |
| Inference | PyTorch evaluation mode on CPU |

Attention gates selectively weight encoder features before concatenation with decoder features, helping the network focus on relevant spatial information.

## Vascular Feature Extraction

| Feature | Description | Classifier input? |
|---|---|---|
| Vessel density | Fraction of all resized image pixels predicted as vessels | Yes |
| Mean calibre | Twice the mean distance-transform value along the skeleton, in resized pixels | No |
| Mean tortuosity | Mean path-length to endpoint-distance ratio for eligible skeleton segments | No |
| Branch junctions | Connected groups of skeleton pixels with at least three graph neighbors | No |
| Segments | Number of eligible segments used for tortuosity | No |

Skeletonization uses Zhang–Suen thinning. CLAHE is provided only as a visualization preview and is not used as input to the trained segmentation model or classifier.

## Experimental Screening Classifier

The application reproduces the fitted one-feature standardization and logistic regression parameters directly in Python. Vessel density is the sole classifier input.

The output is a score between 0 and 1, compared with the saved screening threshold of **0.50**. It is an experimental model score, not a clinically established probability of disease.

### Recorded Evaluation

The bundled website reports the following results for a saved 400-image batch at the 0.50 screening threshold. The figures below are calculated from those reported counts, not from a new evaluation.

| Actual class | Above threshold | Below threshold |
|---|---:|---:|
| Positive | 23 | 17 |
| Negative | 63 | 297 |

| Metric | Value |
|---|---:|
| Accuracy | 80.00% |
| Precision | 26.74% |
| Recall / sensitivity | 57.50% |
| Specificity | 82.50% |
| F1-score | 36.51% |

The batch is imbalanced (40 positive and 360 negative cases); an always-negative baseline would achieve 90% accuracy. These results do not establish clinical effectiveness. The underlying evaluation data and training notebooks are not included in this website distribution, so the results cannot be independently reproduced from this repository alone.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | HTML5, CSS, JavaScript |
| Backend | FastAPI, Uvicorn |
| Deep learning | PyTorch, Attention U-Net |
| Image processing | OpenCV, Pillow |
| Numerical computing | NumPy, SciPy |
| Screening | Fitted standardization and logistic regression |

## Project Structure

```text
RetinaVision-AI/
├── models/
│   ├── attention_unet_best.pth
│   └── vessel_glaucoma_screening_config.json
├── static/
│   ├── index.html
│   └── app.js
├── app.py
├── vascular_features.py
├── vessel_model.py
├── requirements.txt
├── start-website.cmd
├── .python-version
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Saurabhrai08/RetinaVision-AI.git
cd RetinaVision-AI
```

### 2. Create a virtual environment

Use a Python version compatible with the project dependencies; consult `.python-version` for the repository's configured version.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the application

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser. Windows users can also use `start-website.cmd` after installing dependencies.

### 5. Analyze an image

1. Choose a fundus photograph in JPEG, PNG or WebP format.
2. Select **Analyze image**.
3. Review the experimental screening score and threshold comparison.
4. Explore the vessel maps and vascular measurements.

The server accepts images up to 15 MiB and 24 megapixels. Keep the server running while using the website.

## Application Screenshots

<!-- To publish screenshots, create docs/screenshots/ and add the actual images with the filenames below. Remove the comment markers around each image once the corresponding file exists. Use only images you have permission to publish, with no identifiable patient information. -->

### 1. Home and image upload interface

<!-- ![Home and image upload](docs/screenshots/home.png) -->

### 2. Screening result dashboard

<!-- ![Experimental screening result](docs/screenshots/screening-result.png) -->

### 3. Retinal vessel segmentation maps

<!-- ![Green channel, CLAHE, probability map, mask and skeleton](docs/screenshots/vessel-maps.png) -->

### 4. Vascular measurements

<!-- ![Vascular feature measurements](docs/screenshots/vascular-measurements.png) -->

## API Documentation

Interactive FastAPI documentation: [http://127.0.0.1:8765/docs](http://127.0.0.1:8765/docs) (while running locally).

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serve the web interface |
| POST | `/api/screen` | Analyze raw image bytes and return JSON results |

Example request (Windows PowerShell):

```powershell
curl.exe -X POST "http://127.0.0.1:8765/api/screen" -H "Content-Type: image/jpeg" --data-binary "@fundus.jpg"
```

The response includes `vessel_density`, `score`, `threshold`, `above_threshold`, `measurements` and `maps`. Map images are returned as base64-encoded PNG data URLs. The endpoint expects raw image bytes, not multipart form data.

## Dataset and Model Artifacts

The bundled README identifies the original `Glaucoma_screening` notebook as the source of the vessel model and preprocessing. The classifier configuration references a REFUGE training feature CSV. REFUGE images and labels are excluded from this distribution. The pretrained vessel checkpoint and screening configuration are included; training data and notebooks are not.

## Limitations

- The classifier relies exclusively on vessel density, which is not sufficient to establish glaucoma.
- No optic disc/cup segmentation, intraocular pressure or visual field measurements are used by this application.
- Resizing to 256 × 256 may remove fine vascular details.
- Calibre is measured in resized pixels rather than calibrated physical units.
- Image quality, camera differences and population variation may affect results.
- External validation, calibration and clinical evaluation are required before any clinical application.

## Future Enhancements

- Integrate optic disc and cup segmentation and additional validated screening features.
- Evaluate on independent datasets and report segmentation and classification metrics.
- Add image quality assessment and model uncertainty reporting.
- Package the application for reproducible deployment with pinned dependencies.

## Author

**Saurabh Rai** — AI/ML and computer vision project

GitHub: [Saurabhrai08](https://github.com/Saurabhrai08)

## License and Responsible Use

No license is included in the inspected project distribution. Confirm the rights to redistribute the model weights, source code and any dataset-derived assets before publishing or reusing them. Do not upload identifiable patient photographs. This repository is intended for educational and research purposes only.
