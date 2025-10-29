# realtime_webcam_blur_encrypt.py
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from cryptography.fernet import Fernet
import base64
import json
from datetime import datetime

# ---------- Ayarlar ----------
OUTPUT_VIDEO = "webcam_output.mp4"
EMBEDDING_STORE = "encrypted_embeddings.json"
FERNET_KEY_FILE = "fernet.key"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

# ---------- Fernet anahtarı ----------
try:
    with open(FERNET_KEY_FILE, "rb") as f:
        key = f.read()
except FileNotFoundError:
    key = Fernet.generate_key()
    with open(FERNET_KEY_FILE, "wb") as f:
        f.write(key)
fernet = Fernet(key)
print("Fernet key hazır.")

# ---------- Modeller ----------
mtcnn = MTCNN(keep_all=True, device=DEVICE)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# ---------- Yardımcı fonksiyonlar ----------
def pixelate(img, blocks=16):
    (h, w) = img.shape[:2]
    x = max(1, blocks)
    temp = cv2.resize(img, (x, x), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

def encrypt_embedding(embedding_vector):
    b = embedding_vector.tobytes()
    b64 = base64.b64encode(b)
    token = fernet.encrypt(b64)
    return token.decode('utf-8')

encrypted_db = []

# ---------- Webcam başlat ----------
cap = cv2.VideoCapture(0)
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

BOX_SCALE = 1.6
PIXEL_BLOCKS = 12
SAVE_EVERY_N = 5
frame_idx = 0

print("Realtime yüz bulanıklaştırma başlıyor... (ESC ile çık)")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
    faces = mtcnn.detect(frame_rgb)[0]


    if faces is not None:
        for box in faces:
            x1, y1, x2, y2 = [int(b) for b in box]
            # Box enlarge
            cx, cy = (x1+x2)//2, (y1+y2)//2
            w, h = x2-x1, y2-y1
            new_w, new_h = int(w*BOX_SCALE), int(h*BOX_SCALE)
            nx1 = max(0, cx - new_w//2)
            ny1 = max(0, cy - new_h//2)
            nx2 = min(width, cx + new_w//2)
            ny2 = min(height, cy + new_h//2)

            # Crop ve anonymize
            face_roi = frame[ny1:ny2, nx1:nx2]
            if face_roi.size == 0:
                continue
            pix = pixelate(face_roi, PIXEL_BLOCKS)
            gauss = cv2.GaussianBlur(pix, (51,51), 0)
            frame[ny1:ny2, nx1:nx2] = gauss

            # Embedding al
            if frame_idx % SAVE_EVERY_N == 0:
                try:
                    face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (160,160))
                    face_tensor = torch.tensor(face_resized/255.).permute(2,0,1).unsqueeze(0).float().to(DEVICE)
                    face_tensor = (face_tensor - 0.5)/0.5
                    with torch.no_grad():
                        emb = resnet(face_tensor).cpu().numpy().reshape(-1)
                    token = encrypt_embedding(emb)
                    meta = {"frame":frame_idx, "time": datetime.utcnow().isoformat()}
                    encrypted_db.append({"id": len(encrypted_db)+1, "token": token, "meta": meta})
                except:
                    pass

    # Ekranda göster

    out.write(frame)
    cv2.imshow("Realtime Blur", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC ile çık
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# Embedding kaydet
with open(EMBEDDING_STORE, "w") as f:
    json.dump(encrypted_db, f)

print("Bitti. Video kaydedildi:", OUTPUT_VIDEO)
print("Encrypted embeddings kaydedildi:", EMBEDDING_STORE)
