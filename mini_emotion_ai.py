# ============================================================
# MINI EMOTION AI - bản thu nhỏ của Dự án 1 (chỉ phần nhận diện cảm xúc)
# Chạy trên Google Colab: Runtime -> Change runtime type -> GPU (T4)
# Mỗi khối "# %%" là 1 cell, dán lần lượt vào Colab.
# ============================================================

# %% 1. Thư viện
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# %% 2. Lấy dữ liệu
# Cách 1: dùng file CSV của khóa (vd: icml_face_data.csv hoặc emotion.csv) để trên Google Drive
from google.colab import drive
drive.mount('/content/drive')
CSV_PATH = '/content/drive/MyDrive/emotion.csv'   # <-- SỬA đường dẫn cho đúng file của bạn

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()               # file FER hay có cột ' pixels' bị dư dấu cách
print(df.shape)
print(df['emotion'].value_counts().sort_index())

# Tên cảm xúc (theo bộ FER2013 gốc; bộ của khóa chỉ có 5 nhóm 0-4)
EMOTIONS = {0: 'Giận', 1: 'Ghê tởm', 2: 'Sợ/Buồn', 3: 'Vui', 4: 'Ngạc nhiên', 5: 'Buồn', 6: 'Bình thường'}

# %% 3. Chuyển chuỗi pixel -> ảnh 48x48, chuẩn hóa về 0-1
X = np.stack(df['pixels'].apply(lambda s: np.array(s.split(), dtype='float32')).values)
X = X.reshape(-1, 48, 48, 1) / 255.0
labels = sorted(df['emotion'].unique())
label_to_idx = {l: i for i, l in enumerate(labels)}
y = df['emotion'].map(label_to_idx).values
NUM_CLASSES = len(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42)
print('Train:', X_train.shape, ' Test:', X_test.shape)

# %% 4. Xem thử vài ảnh
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].squeeze(), cmap='gray')
    plt.title(EMOTIONS.get(labels[y_train[i]], labels[y_train[i]]))
    plt.axis('off')
plt.show()

# %% 5. Mô hình CNN nhỏ (có tăng cường dữ liệu ngay trong mô hình)
augment = models.Sequential([
    layers.RandomFlip('horizontal'),     # lật ngang: cảm xúc không đổi nên không cần sửa nhãn
    layers.RandomRotation(0.05),
    layers.RandomContrast(0.2),
])

model = models.Sequential([
    layers.Input((48, 48, 1)),
    augment,
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dense(NUM_CLASSES, activation='softmax'),
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# %% 6. Huấn luyện (~vài phút trên GPU)
history = model.fit(X_train, y_train,
                    validation_split=0.1,
                    epochs=15, batch_size=64,
                    callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='validation')
plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.legend(); plt.show()

# %% 7. Đánh giá
y_pred = model.predict(X_test).argmax(axis=1)
names = [EMOTIONS.get(l, str(l)) for l in labels]
print(classification_report(y_test, y_pred, target_names=names))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.xticks(range(NUM_CLASSES), names, rotation=45); plt.yticks(range(NUM_CLASSES), names)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        plt.text(j, i, cm[i, j], ha='center', va='center')
plt.xlabel('Dự đoán'); plt.ylabel('Thực tế'); plt.title('Ma trận nhầm lẫn'); plt.show()

# %% 8. Thử dự đoán 1 ảnh
i = np.random.randint(len(X_test))
prob = model.predict(X_test[i:i+1])[0]
plt.imshow(X_test[i].squeeze(), cmap='gray'); plt.axis('off')
plt.title(f"Thật: {names[y_test[i]]} | Đoán: {names[prob.argmax()]} ({prob.max():.0%})")
plt.show()
