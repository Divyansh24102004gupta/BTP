import os
import pandas as pd

# ================= PATHS =================
BASE_DIR = "/DATA/deeksha_2422cs19/mimic_data"
INPUT_CSV = os.path.join(BASE_DIR, "mimic-cxr-2.0.0-chexpert.csv")
FILES_DIR = os.path.join(BASE_DIR, "files")

OUTPUT_DIR = "/DATA/deeksha_2422cs19/divyanshu"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "chexpert_preprocessed.csv")

# ================= LABELS =================
labels = [
    "Atelectasis","Cardiomegaly","Consolidation","Edema",
    "Enlarged Cardiomediastinum","Fracture","Lung Lesion",
    "Lung Opacity","No Finding","Pleural Effusion",
    "Pleural Other","Pneumonia","Pneumothorax","Support Devices"
]

# ================= LOAD DATA =================
print(" Loading CSV...")
df = pd.read_csv(INPUT_CSV)

# ================= PREPROCESS LABELS =================
print(" Cleaning labels...")

def clean_label(x):
    if x == 1 or x == 1.0:
        return 1
    else:
        return 0

for col in labels:
    df[col] = df[col].apply(clean_label)

# ================= BUILD IMAGE PATHS =================
print(" Building image paths... (this will take time)")

def build_paths(row):
    subject = f"p{int(row['subject_id'])}"
    study = f"s{int(row['study_id'])}"
    path = os.path.join(FILES_DIR, subject[:3], subject, study)

    if not os.path.exists(path):
        return []

    return [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".jpg")]

rows = []
for i, (_, r) in enumerate(df.iterrows()):
    if i % 1000 == 0:
        print(f"Processed {i} rows")

    paths = build_paths(r)
    for p in paths:
        new = r.copy()
        new["image_path"] = p
        rows.append(new)

df = pd.DataFrame(rows)

print(" Total images:", len(df))

# ================= SAVE =================
df.to_csv(OUTPUT_CSV, index=False)

print(" Preprocessing complete!")
print("Saved at:", OUTPUT_CSV)

# ================= CHECK SAMPLE =================
print("\n Sample rows:")
print(df[["image_path"] + labels].head())