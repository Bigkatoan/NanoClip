# NanoClip — Hướng Dẫn Sử Dụng Model

> Download model: [link](https://drive.google.com/file/d/1VDHQ9VnFkOUvksgrfhJk926YzKbrmMVP/view?usp=sharing)

> **NanoClip** là một mô hình CLIP thu gọn (~14.84M tham số), được train trên tập CC12M để học **biểu diễn chung (joint embedding)** giữa ảnh và văn bản.  
> Checkpoint hiện tại: **`checkpoint_epoch019.pt`** (epoch 19/30).

---

## 📁 Cấu Trúc Thư Mục

```
nano_clip_deploy/
│
├── checkpoint_epoch019.pt   # 🔑 Trọng số model (170 MB)
├── nano_clip.toml           # Cấu hình model (tham chiếu)
├── infer.py                 # Script inference tiện dụng (CLI + Python API)
├── README.md                # File này
│
└── nano_clip/               # Source code model
    ├── models/
    │   ├── clip.py          # NanoClip — model chính (encode_image, encode_text)
    │   ├── image_encoder.py # NanoViT — Vision Transformer ~5M params
    │   └── text_encoder.py  # NanoTextEncoder — Transformer ~9.82M params
    ├── data/
    │   ├── tokenizer.py     # NanoTokenizer (tiktoken cl100k_base, vocab=32k)
    │   └── transforms.py    # ImageNet normalize transforms
    └── utils/
        └── checkpointing.py # load_checkpoint()
```

---

## ⚙️ Cài Đặt Dependencies

```bash
pip install torch>=2.2 torchvision>=0.17 tiktoken>=0.7 pillow>=10.0
```

> **Lưu ý:** Không cần cài gói `nano_clip` riêng — `infer.py` tự động tìm thư mục `nano_clip/` cạnh nó.

---

## 🚀 Sử Dụng Nhanh (Python API)

### 1. Load Model

```python
from infer import NanoClipInference

model = NanoClipInference(
    checkpoint="checkpoint_epoch019.pt",
    device="cuda",   # hoặc "cpu", hoặc None để auto-detect
)
# Output: ✅ NanoClip loaded | Device: cuda | Params: 14,840,706
```

### 2. Encode Ảnh → Vector

```python
# Từ đường dẫn file
img_emb = model.encode_image("cat.jpg")    # shape: (128,)

# Từ PIL Image
from PIL import Image
pil_img = Image.open("cat.jpg").convert("RGB")
img_emb = model.encode_image(pil_img)

print(img_emb.shape)   # torch.Size([128])
print(img_emb.norm())  # tensor(1.)  — luôn L2-normalized
```

### 3. Encode Text → Vector

```python
txt_emb = model.encode_text("a cat sitting on a sofa")  # shape: (128,)

# Encode nhiều câu cùng lúc (batch)
txt_embs = model.encode_texts([
    "a cat sitting on a sofa",
    "a dog running on the beach",
    "a red sports car",
])  # shape: (3, 128)
```

### 4. Tính Độ Tương Đồng Ảnh–Text

```python
score = model.similarity("cat.jpg", "a cat on a sofa")
print(f"Similarity: {score:.4f}")
# Output: Similarity: 0.3421

# Giải thích score:
# > 0.35  → Rất liên quan
# 0.15–0.35 → Có liên quan
# < 0.15   → Ít liên quan
```

### 5. Zero-Shot Classification

Phân loại ảnh vào nhiều nhãn mà không cần fine-tune:

```python
results = model.classify(
    image="cat.jpg",
    labels=["a cat", "a dog", "a bird", "a car"],
    prompt_template="a photo of {label}",  # có thể tùy chỉnh
)

for label, score in results:
    print(f"{label:<20} {score:.4f}")

# Output:
# a cat               0.7812
# a dog               0.1023
# a bird              0.0892
# a car               0.0273
```

### 6. Image Retrieval (Tìm Ảnh Theo Query)

Tìm ảnh phù hợp nhất với một câu mô tả:

```python
import glob

image_paths = glob.glob("images/*.jpg")

results = model.retrieve_images(
    query_text="a photo of a sunset over the ocean",
    image_paths=image_paths,
    top_k=5,
)

for rank, (path, score) in enumerate(results, 1):
    print(f"#{rank} ({score:.4f})  {path}")
```

---

## 💻 Sử Dụng Qua CLI

Script `infer.py` hỗ trợ chạy trực tiếp từ terminal:

```bash
# Xem trợ giúp
python infer.py --help

# Encode ảnh
python infer.py encode-image --image cat.jpg

# Encode text
python infer.py encode-text --text "a cat sitting on a sofa"

# Tính similarity ảnh-text
python infer.py similarity --image cat.jpg --text "a cat on a sofa"

# Zero-shot classification
python infer.py classify \
    --image cat.jpg \
    --labels "a cat" "a dog" "a car" "a bicycle"

# Tìm ảnh khớp nhất với query
python infer.py retrieve \
    --query "sunset over the ocean" \
    --images img1.jpg img2.jpg img3.jpg \
    --top-k 3

# Dùng checkpoint khác hoặc chạy trên CPU
python infer.py --checkpoint path/to/other.pt --device cpu similarity \
    --image img.jpg --text "some caption"
```

---

## 🔬 Kiến Trúc Model

```
Input ảnh (224×224×3)
    ↓ PatchEmbed (patch 16×16 → 196 patches)
    ↓ NanoViT (depth=6, heads=4, embed_dim=256)
    ↓ CLS token → Linear (256→128)
    ↓ L2 Normalize
Image Embedding ∈ ℝ¹²⁸

Input text (string)
    ↓ NanoTokenizer (tiktoken cl100k_base, vocab=32k, max_len=77)
    ↓ NanoTextEncoder (depth=2, heads=4, embed_dim=256)
    ↓ [EOS] position output → Linear (256→128)
    ↓ L2 Normalize
Text Embedding ∈ ℝ¹²⁸

Similarity = dot_product(Image Embedding, Text Embedding)
           = cosine_similarity (vì đã L2-normalized)
```

| Component | Params | Chi tiết |
|---|---|---|
| NanoViT (image encoder) | ~5.02M | ViT patch/16, depth=6, heads=4 |
| NanoTextEncoder | ~9.82M | Transformer depth=2, heads=4 |
| **Tổng** | **~14.84M** | proj_dim=128 |

---

## 📊 Hiệu Năng Hiện Tại

> Đánh giá trên 8 mẫu validation cố định (val set 5,000 ảnh):

| Metric | Epoch 1 | Epoch 19 | Epoch 22 |
|---|---|---|---|
| Mean GT Rank T→I | ~878 | ~(tốt hơn E1) | **~114** |
| GT ★ hits trong top-3 (I→T) | 0/8 | ≥ 2/8 | **3/8** |

- **Distinct concepts** (icon rõ ràng, ảnh đặc thù): rank 1-10 ổn định
- **Noisy/ambiguous captions**: rank cao hơn (data quality issue)

> ⚠️ Training chưa hoàn thành (epoch 22/30). Checkpoint epoch 19 là mới nhất được lưu.

---

## 🛠 Advanced: Lấy Embedding Thô để Dùng Downstream

Vector embedding từ NanoClip có thể dùng làm **feature extractor** cho:
- Classification (SVM, logistic regression trên embeddings)
- Clustering ảnh
- Visual search engine

```python
import numpy as np
from infer import NanoClipInference

model = NanoClipInference()

# Build image feature database
image_paths = [...]
embeddings = model.encode_images(image_paths).numpy()  # (N, 128)
np.save("image_features.npy", embeddings)

# Query lúc sau
query_emb = model.encode_text("a red car").numpy()     # (128,)
scores = embeddings @ query_emb                         # (N,)
top5 = np.argsort(scores)[::-1][:5]
```

---

## ❗ Lưu Ý Quan Trọng

1. **Ảnh phải resize về 224×224** — `infer.py` tự động xử lý qua `CenterCrop + Normalize`
2. **Text phải là tiếng Anh** — tokenizer dùng GPT-4 BPE (cl100k_base), không tối ưu cho tiếng Việt
3. **Max text length = 77 tokens** — câu dài hơn bị cắt
4. **Embeddings đã L2-normalized** — dot product = cosine similarity
5. **Checkpoint epoch 19 chưa phải final** — sau khi train đủ 30 epoch, dùng checkpoint epoch 29

---

## 📞 Ghi Chú Kỹ Thuật

- **Tokenizer:** tiktoken `cl100k_base` (GPT-4), vocab được giới hạn 32,000 tokens
- **Image normalization:** ImageNet mean/std `([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`
- **Loss:** InfoNCE contrastive loss với learnable temperature
- **Optimizer:** AdamW (lr=1e-3, weight_decay=0.1, warm-up 5%)
- **Mixed precision:** bf16

---

*Model được train bởi NanoClip project | Checkpoint: epoch19/30*
