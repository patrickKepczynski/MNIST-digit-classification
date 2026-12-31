# MNIST Digit Classification

**Handwritten digit recognition with scikit-learn, comparative model evaluation and an interactive Streamlit application.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-Data%20%26%20ML-3776AB)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B)](https://mnist-keppa.streamlit.app/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)](https://jupyter.org/)

[Try the Streamlit app](https://mnist-keppa.streamlit.app/) | [Training notebook](MNIST_ML_model.ipynb) | [Svenska](#svenska)

> [!NOTE]
> The hosted demo may go to sleep during inactivity. If the Streamlit wake-up screen appears, follow its instructions. The notebook preserves the original training and evaluation results.

## Live demo

Draw a handwritten digit from 0 to 9 and receive a prediction from the deployed Extra Trees classifier.

![Interactive MNIST classification demo](docs/screenshots/live-demo.webp)

*Live Streamlit inference: the handwritten digit 2 is correctly classified. The selected model configuration achieved 97.24% accuracy on the held-out test set.*

[Try the live demo](https://mnist-keppa.streamlit.app/)

## Overview

Can classical machine learning recognize handwritten digits accurately enough to power an interactive application?

This project explores that question using the MNIST dataset. It compares three classifiers and two pixel representations, tunes the best-performing model, evaluates it on a held-out test set and deploys a retrained Extra Trees classifier in a Streamlit app. Users draw a digit from 0 to 9 and receive a prediction based on their drawing.

| Metric | Recorded result |
| --- | ---: |
| Images in MNIST | 70,000 |
| Input features | 784 (28 × 28 pixels) |
| Target classes | 10 (digits 0–9) |
| Training / holdout split | 56,000 / 14,000 |
| Final five-fold CV accuracy | **97.24%** |
| Held-out test accuracy | **97.24%** |

The metrics above are recorded in the executed training notebook, rounded to two decimal places. They describe the evaluated model before final retraining on all 70,000 images, not a measured accuracy on drawings submitted to the app.

## Model development and evaluation

The [training notebook](MNIST_ML_model.ipynb) covers the full workflow:

- **Data ingestion and EDA:** retrieve MNIST via OpenML, inspect class distributions, pixel intensities and digit examples.
- **Data preparation:** use an 80/20 stratified split with `random_state=42`; compare original grayscale pixel intensities with binary pixel values. Fit a separate standardization for each representation using the training data.
- **Model selection:** compare Random Forest, Extra Trees and Logistic Regression using five-fold `GridSearchCV` with accuracy as the scoring metric.
- **Error analysis:** inspect cross-validated predictions for the winning configuration using a confusion matrix.
- **Hyperparameter optimization:** refine the Extra Trees configuration, evaluate it on the held-out test set and retrain for deployment.

### Initial model comparison

| Classifier | Grayscale CV accuracy | Binary CV accuracy |
| --- | ---: | ---: |
| Extra Trees | 97.01% | **97.11%** |
| Random Forest | 96.70% | 96.76% |
| Logistic Regression | 91.89% | 90.76% |

Binarization slightly improved the two tree-based models but reduced Logistic Regression's accuracy. Extra Trees with binary pixels was selected for further tuning.

### Final model

A second grid search evaluated 12 Extra Trees parameter combinations across five folds (60 fits). The selected configuration was:

```python
ExtraTreesClassifier(
    n_estimators=200,
    max_depth=30,
    min_samples_split=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
)
```

The mean CV accuracy improved from 97.11% to 97.24%. The final holdout evaluation also returned 97.24% accuracy at the displayed precision. Subsequently, the notebook refits the chosen model and a new scaler on all 70,000 images and exports both with Joblib.

## Architecture

```mermaid
flowchart TD
    subgraph TRAIN["Model development"]
        A["OpenML: MNIST 70,000 images"] --> B["EDA and stratified 80/20 split"]
        B --> C["Training: 56,000 images"]
        B --> H["Holdout: 14,000 images"]
        C --> D["Grayscale vs. binary preprocessing"]
        D --> E["Model comparison and five-fold GridSearchCV"]
        E --> F["Tuned Extra Trees classifier"]
        F --> G["Holdout accuracy: 97.24%"]
        H --> G
        G --> I["Refit model and scaler on all 70,000 images"]
        I --> J["Joblib model and scaler"]
    end

    subgraph APP["Interactive inference"]
        K["Draw a digit in Streamlit"] --> L["Invert colors, threshold and crop"]
        L --> M["Resize and center in 28 x 28 image"]
        M --> N["Flatten and binarize 784 pixels"]
        N --> O["Apply saved scaler"]
        O --> P["Extra Trees prediction"]
        P --> Q["Display digit 0–9"]
    end

    J --> O
    J --> P
```

## Interactive inference

The canvas input requires preprocessing to resemble the images used during training. In [app.py](app.py), the application:

1. Captures a drawing on a 280 × 280 canvas.
2. Inverts the image to white ink on a black background and removes pixel intensities below 50.
3. Crops the drawing to its bounding box and resizes it proportionally to fit within 20 × 20 pixels.
4. Uses center-of-mass alignment to place it on a 28 × 28 black image.
5. Converts the image into a binary vector of 784 features, applies the saved scaler and predicts a digit.

The model and scaler are cached with `st.cache_resource` to avoid loading them again on each Streamlit rerun.

## Technology stack

| Technology | Purpose |
| --- | --- |
| [Python](https://www.python.org/) | Training, preprocessing and inference |
| [scikit-learn](https://scikit-learn.org/) | Classifiers, scaling, cross-validation and hyperparameter search |
| NumPy, pandas, Matplotlib | Numerical processing, EDA and model evaluation |
| Pillow, SciPy | Image processing and center-of-mass alignment |
| [Streamlit](https://streamlit.io/), streamlit-drawable-canvas | Interactive digit drawing and prediction |
| Joblib, Git LFS | Model persistence and large-file storage |
| Jupyter, OpenML | Training notebook and dataset retrieval |

## Project structure

```text
MNIST-digit-classification/
├── MNIST_ML_model.ipynb          # Training, EDA, evaluation and export
├── app.py                       # Streamlit inference application
├── best_model_deploy.joblib      # Trained classifier (Git LFS)
├── scaler_deploy.joblib          # Fitted StandardScaler
├── requirements.txt              # App dependencies
├── .gitattributes               # Git LFS configuration
├── docs/
│   ├── tech-stack.svg            # Local README badges
│   └── screenshots/
│       └── live-demo.webp        # Working Streamlit demo
├── README.md
└── LICENSE
```

The core implementation files are listed above. The original course theory Q&A notebook is separate from the application and is not required for training or inference.

## Run locally

Install Python and [Git LFS](https://git-lfs.com/). Clone the repository and retrieve the actual model artifact (approximately 558 MB):

```bash
git lfs install
git clone https://github.com/patrickKepczynski/MNIST-digit-classification.git
cd MNIST-digit-classification
git lfs pull
python -m venv .venv
```

Activate the environment. On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the app dependencies and launch Streamlit:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The serialized model was created with scikit-learn; loading it requires compatible dependency versions. Both serialized artifacts were created with scikit-learn 1.8.0, which is pinned in `requirements.txt`. The deployed canvas explicitly requests image data for inference. Other dependencies are not yet fully pinned. If compatibility problems occur, check the installed dependency versions before considering retraining. Only load Joblib artifacts from trusted sources.

### Reproduce the training

Install the additional notebook dependencies:

```bash
python -m pip install jupyter pandas matplotlib
jupyter notebook MNIST_ML_model.ipynb
```

The notebook downloads `mnist_784` (version 1) from OpenML and records model comparison, tuning and test results. Training time depends on hardware; the second grid search took approximately 25 minutes in the original run.

## Evaluation notes

- The 97.24% result uses this project's randomized stratified holdout, rather than the canonical MNIST 60,000/10,000 split.
- Standardization was fitted before cross-validation on the full training subset. A future reproducibility improvement is to place learned preprocessing inside the cross-validation pipeline so each fold independently fits its scaler.
- Drawings from a mouse or touchscreen may differ from MNIST; the holdout metric is not a guarantee of application accuracy.

## Dataset and license

MNIST was developed by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. The dataset is retrieved from [OpenML: mnist_784, version 1 (ID 554)](https://www.openml.org/search?type=data&id=554).

The original project code and documentation are provided under the [MIT License](LICENSE). Third-party libraries, MNIST data and any course materials retain their own applicable rights and terms.

---

## Svenska

**Handskriftsigenkänning med klassisk maskininlärning och en interaktiv Streamlit-applikation.**

Projektet jämför Random Forest, Extra Trees och Logistic Regression på 70 000 bilder från MNIST. Två olika pixelrepresentationer utvärderas: gråskala och binariserade pixlar. Extra Trees med binarisering presterade bäst och finjusterades med femfaldig korsvalidering och GridSearchCV.

- **97,24 % korrekta klassificeringar** på den separata testmängden med 14 000 bilder.
- **200 träd** och maximalt träddjup på 30 i den valda modellen.
- Modellen och skalaren tränades därefter om på hela datasetet inför driftsättning.
- Streamlit-appen förbehandlar ritade siffror med färginvertering, beskärning, omskalning, masscentrering och binarisering innan prediktion.

[Öppna Streamlit-appen](https://mnist-keppa.streamlit.app/) | [Träningsnotebook med resultat](MNIST_ML_model.ipynb)

Kodkommentarerna och träningsnotebookens dokumentation är huvudsakligen på svenska. Instruktioner för lokal körning finns i den engelska dokumentationen ovan.
