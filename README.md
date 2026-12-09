# Age and Gender Detection System

Django web application that detects faces in an uploaded photo and predicts the **estimated age** and **gender** of each person
with a deep learning model trained on UTKFace.

> Fill the `[...]` placeholders in sections 3–5 with the numbers printed by the training notebook before submitting.

## 1. Dataset

- **UTKFace** (Kaggle: `jangedoo/utkface-new`), about 23.7k face images. Labels come from the file names: `[age]_[gender]_[race]_[date].jpg`.
- Cleaning: invalid gender/age removed, ages limited to 1–100, unreadable images removed -> **23,687** images.
- Ethnicity labels are **not** used for training, only to audit fairness in the evaluation.
- **Leakage-free split:** near-duplicate faces are found with a perceptual hash (dHash, Hamming distance ≤ 5) and grouped; the split
  (70% / 15% / 15%) is made **by group**, so no near-duplicate face appears in two splits.

## 2. Model and training settings

| Item | Value |
|---|---|
| Backbones compared | MobileNetV2, EfficientNet-B0 (EfficientNet-B2 optional), all ImageNet-pretrained |
| Heads | age regression (1 output), gender classification (2 outputs) |
| Input | 224 × 224, ImageNet mean/std |
| Loss | CrossEntropy (gender) + 5 × L1 (age, scaled to 0–1) |
| Fine-tuning | gradual unfreezing: epochs 1–3 heads only, 4–10 heads + last half of backbone, 11+ whole network |
| Learning rates | early blocks 5e-5, late blocks 2e-4, heads 1e-3, AdamW, cosine decay |
| Epochs | up to 50, early stopping (patience 10), batch size 64, mixed precision |
| Augmentation | flip, rotation ±10°, shift 5%, zoom 0.85–1.15, colour jitter |
| Best model | chosen on validation: `age MAE − 10 × gender accuracy` (lower is better) |

## 3. Results (test set, leakage-free split)

| Backbone | Best epoch | Gender acc. | Precision | Recall | F1 | Age MAE | Age RMSE | ±5 years |
|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| EfficientNet-B0 | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

Breakdowns (MAE per age group 1–10 / 11–20 / 21–40 / 41–60 / 61+, by gender, by ethnicity), the confusion matrix and the error histogram are
saved by the notebook in `Drive/Age_Gender_Detection/model_output_<backbone>/eval/`. Add the images and tables here.

## 4. Experiment log (what was tried and why)

| # | Experiment | Why | Result |
|---|---|---|---|
| 1 | v1: MobileNetV2, SmoothL1 on scaled age, 15 epochs, random split | baseline | ages looked inaccurate |
| 2 | v2: switched age loss to L1, 50 epochs, early stopping, AMP | SmoothL1 on 0–1 targets gives a very weak gradient | validation MAE ≈ 5.0; **test MAE 4.71, gender acc. 93.70%** (random split, see leakage below) |
| 3 | v3: leakage check + group-aware split | UTKFace has near-duplicate faces; random split can inflate scores | [fill: % of old test images with a duplicate in train = `[ ]`] |
| 4 | v3: gradual unfreezing + discriminative LR | recommended fine-tuning; protects generic features | [fill] |
| 5 | v3: EfficientNet-B0 backbone | stronger backbone than MobileNetV2 | [fill] |
| 6 | MTCNN instead of Haar Cascade | Haar misses faces with glasses/angles/low light | [fill after real-world test] |
| 7 | Flip test-time augmentation + low-confidence fallback | avoid showing wrong ages | [fill after real-world test] |

**Not done (and why):** a model pretrained on IMDB-WIKI was not used, because torchvision does not ship such weights and no verified PyTorch
checkpoint was available offline. It can be added later by loading those weights into `build_backbone`. RetinaFace and MediaPipe were not
tested; MTCNN was chosen because it installs as a pure PyTorch package. Add failed attempts here honestly, e.g. if EfficientNet does not beat MobileNetV2.

## 5. Real-world test

Put 20–30 real photos (varied age, lighting, angle, glasses) in a folder. To measure the age error, add the true age to the file name, e.g. `sara_age24.jpg`.

```powershell
python manage.py batch_predict path\to\photos
```

Annotated images and `results.csv` are written to `media/batch_results/`. Add screenshots and the summary line printed at the end:

[fill: images `[ ]`, no face `[ ]`, low-confidence faces `[ ]`, MAE `[ ]`]

## 6. Known limitations

- Age is an estimate: the typical error is about 4–5 years and is larger for children and people over 60 (fewer training images).
- UTKFace images are tightly cropped, aligned and of limited quality; photos with different lighting, makeup, filters or angles can shift the predictions (domain shift).
- Gender is a binary label (Male/Female) taken from the dataset; it is a prediction from appearance, not a statement about a person's identity.
- Ethnicity labels in UTKFace are coarse; per-group differences in the results are reported for transparency, not as a claim about people.
- The model should not be used for decisions that affect people.
- **App fallback:** a face is marked **Low confidence** (and its age is not presented as a result) if it is smaller than 64 px, if gender confidence is below 70%,
  or if the age estimates of the original and the mirrored face differ by more than 6 years. The thresholds are in `config/settings.py`.
  If no face is found, the app shows "No face detected".

## 7. How to run

**A. Train (Google Colab)**
1. Upload `notebooks/age_gender_training_v3.ipynb` to Colab, use a **T4 GPU**.
2. The dataset must be in `My Drive/Age_Gender_Detection/` (`UTKFace.zip` or the `UTKFace` folder).
3. Set `BACKBONE` in the first code cell, run the cells one by one, then repeat with the other backbone and compare (last cell).
4. Download `best_model.pt` and `model_config.json` (also saved in `Age_Gender_Detection/model_output_<backbone>/`).

**B. Run the website (VS Code terminal, in the folder that contains `manage.py`)**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install facenet-pytorch --no-deps
```
Copy `best_model.pt` and `model_config.json` into the `model/` folder, then:
```powershell
python manage.py migrate
python manage.py runserver
```
Open http://127.0.0.1:8000/. (macOS/Linux: `python3 -m venv venv` and `source venv/bin/activate`.)

## 8. Project structure

```
age_gender_detection/
├── manage.py, requirements.txt, README.md
├── config/                    settings (detector + low-confidence thresholds), urls
├── detection/
│   ├── ai_model.py            backbones, model loading, flip-TTA inference
│   ├── face_detector.py       MTCNN (default) / Haar Cascade fallback
│   ├── pipeline.py            detect -> crop -> predict -> low-confidence check -> draw
│   ├── views.py, forms.py, utils.py, models.py, admin.py, urls.py
│   └── management/commands/batch_predict.py   real-world batch test
├── templates/  static/  media/
├── model/                     best_model.pt + model_config.json
└── notebooks/                 age_gender_training_v3.ipynb (current), age_gender_training_v2.ipynb (earlier)
```
