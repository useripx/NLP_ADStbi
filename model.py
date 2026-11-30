import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocessing import preprocess

# path dataset dan output model
base_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(base_dir, 'dataset', 'extracted', 'splits', 'under_sampling', 'train.csv')
eval_path = os.path.join(base_dir, 'dataset', 'extracted', 'splits', 'under_sampling', 'eval.csv')
model_dir = os.path.join(base_dir, 'model')
os.makedirs(model_dir, exist_ok=True)

print("Membaca dataset...")
df_train = pd.read_csv(train_path)
df_eval = pd.read_csv(eval_path)

# pakai stemming=False atau True (False jauh lebih cepat untuk 5000 baris, True lebih akurat)
# kita pakai stemming=True tapi tampilkan progres sederhana
print(f"Preprocessing {len(df_train)} data training...")
X_train_teks = df_train['text'].fillna('').apply(lambda x: preprocess(x, pakai_stemming=True))
y_train = df_train['label']

print(f"Preprocessing {len(df_eval)} data evaluasi...")
X_eval_teks = df_eval['text'].fillna('').apply(lambda x: preprocess(x, pakai_stemming=True))
y_eval = df_eval['label']

# representasi teks TF-IDF
print("Membuat fitur TF-IDF...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train = tfidf.fit_transform(X_train_teks)
X_eval = tfidf.transform(X_eval_teks)

# 1. Latih Naive Bayes
print("\n--- Evaluasi Naive Bayes ---")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
pred_nb = nb_model.predict(X_eval)
acc_nb = accuracy_score(y_eval, pred_nb)
print(f"Akurasi Naive Bayes: {acc_nb:.4f}")
print(classification_report(y_eval, pred_nb, target_names=['Non-Sarkasme', 'Sarkasme']))

# 2. Latih SVM (pakai CalibratedClassifierCV supaya ada probabilitas/confidence score)
print("\n--- Evaluasi SVM ---")
svm_base = LinearSVC(class_weight='balanced', random_state=42)
svm_model = CalibratedClassifierCV(svm_base)
svm_model.fit(X_train, y_train)
pred_svm = svm_model.predict(X_eval)
acc_svm = accuracy_score(y_eval, pred_svm)
print(f"Akurasi SVM: {acc_svm:.4f}")
print(classification_report(y_eval, pred_svm, target_names=['Non-Sarkasme', 'Sarkasme']))

# Pilih model terbaik dan simpan
if acc_svm >= acc_nb:
    best_model = svm_model
    best_name = "SVM"
    best_acc = acc_svm
    best_cm = confusion_matrix(y_eval, pred_svm)
else:
    best_model = nb_model
    best_name = "Naive Bayes"
    best_acc = acc_nb
    best_cm = confusion_matrix(y_eval, pred_nb)

print(f"\nModel terbaik: {best_name} (Akurasi: {best_acc:.4f})")
print("Confusion Matrix:")
print(best_cm)

# simpan model, tfidf, dan info evaluasi
joblib.dump(best_model, os.path.join(model_dir, 'model.pkl'))
joblib.dump(tfidf, os.path.join(model_dir, 'tfidf.pkl'))
joblib.dump({
    'nama_model': best_name,
    'akurasi_nb': acc_nb,
    'akurasi_svm': acc_svm,
    'akurasi_terbaik': best_acc,
    'jumlah_train': len(df_train),
    'jumlah_eval': len(df_eval),
    'confusion_matrix': best_cm.tolist()
}, os.path.join(model_dir, 'info.pkl'))

print("\nModel berhasil disimpan ke folder model/")
