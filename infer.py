#!/usr/bin/env python3
"""
NanoClip — Inference Script
============================
Các chức năng chính:
  1. Encode một ảnh → vector embedding
  2. Encode một đoạn text → vector embedding
  3. Tính độ tương đồng ảnh-text (zero-shot classification)
  4. Tìm kiếm ảnh khớp nhất với một câu query (image retrieval)

Chạy nhanh:
  python infer.py --help
  python infer.py encode-image --image path/to/image.jpg
  python infer.py encode-text --text "a cat sitting on a chair"
  python infer.py similarity --image img.jpg --text "a cat"
  python infer.py classify --image img.jpg --labels "a cat" "a dog" "a car"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Đảm bảo thư mục chứa module nano_clip nằm trong sys.path
DEPLOY_DIR = Path(__file__).parent
sys.path.insert(0, str(DEPLOY_DIR))

import torch
import torch.nn.functional as F
from PIL import Image

# ── Imports nội bộ ─────────────────────────────────────────────────────────────
from nano_clip.models.clip import build_nano_clip
from nano_clip.data.tokenizer import NanoTokenizer
from nano_clip.data.transforms import get_val_transforms
from nano_clip.utils.checkpointing import load_checkpoint


# ── Hằng số mặc định ───────────────────────────────────────────────────────────
DEFAULT_CHECKPOINT = DEPLOY_DIR / "checkpoint_epoch019.pt"

# Cấu hình model (phải khớp với lúc train)
MODEL_CONFIG = dict(
    img_size=224,
    patch_size=16,
    image_embed_dim=256,
    image_depth=6,
    image_heads=4,
    vocab_size=32000,
    max_len=77,
    text_embed_dim=256,
    text_depth=2,
    text_heads=4,
    proj_dim=128,
)


# ── Lớp NanoClipInference ──────────────────────────────────────────────────────
class NanoClipInference:
    """Wrapper tiện dụng cho NanoClip inference.

    Args:
        checkpoint: Đường dẫn đến file .pt checkpoint.
        device:     'cuda', 'cpu', hoặc None (tự detect).
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Build model
        self.model = build_nano_clip(**MODEL_CONFIG, pad_token_id=NanoTokenizer.PAD_ID)
        load_checkpoint(checkpoint, self.model, device=self.device)
        self.model = self.model.to(self.device).eval()

        # Tokenizer & transforms
        self.tokenizer = NanoTokenizer(
            vocab_size=MODEL_CONFIG["vocab_size"],
            max_len=MODEL_CONFIG["max_len"],
        )
        self.transform = get_val_transforms(MODEL_CONFIG["img_size"])

        print(f"✅ NanoClip loaded | Device: {self.device} | Params: {self.model.num_params():,}")

    # ── Encode ảnh ─────────────────────────────────────────────────────────────
    def encode_image(self, image: str | Path | Image.Image) -> torch.Tensor:
        """Encode một ảnh thành vector embedding L2-normalized.

        Args:
            image: Đường dẫn file ảnh hoặc PIL.Image object.

        Returns:
            Tensor shape (proj_dim,) — normalized embedding.
        """
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)  # (1, 3, 224, 224)
        with torch.no_grad():
            emb = self.model.encode_image(tensor)
        return emb.squeeze(0).cpu()  # (proj_dim,)

    def encode_images(self, images: list[str | Path | Image.Image]) -> torch.Tensor:
        """Encode batch ảnh, trả về (N, proj_dim)."""
        tensors = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.open(img).convert("RGB")
            tensors.append(self.transform(img))
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            embs = self.model.encode_image(batch)
        return embs.cpu()

    # ── Encode text ────────────────────────────────────────────────────────────
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode một câu text thành vector embedding L2-normalized.

        Args:
            text: Chuỗi văn bản tiếng Anh (tối đa ~75 tokens).

        Returns:
            Tensor shape (proj_dim,) — normalized embedding.
        """
        ids = self.tokenizer(text).unsqueeze(0).to(self.device)  # (1, max_len)
        with torch.no_grad():
            emb = self.model.encode_text(ids)
        return emb.squeeze(0).cpu()

    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Encode batch texts, trả về (N, proj_dim)."""
        ids = torch.stack([self.tokenizer(t) for t in texts]).to(self.device)
        with torch.no_grad():
            embs = self.model.encode_text(ids)
        return embs.cpu()

    # ── Similarity ─────────────────────────────────────────────────────────────
    def similarity(
        self,
        image: str | Path | Image.Image,
        text: str,
    ) -> float:
        """Tính cosine similarity giữa ảnh và text.

        Returns:
            float trong [-1, 1]. Giá trị càng cao càng liên quan.
        """
        img_emb = self.encode_image(image)   # (proj_dim,)
        txt_emb = self.encode_text(text)     # (proj_dim,)
        return float(torch.dot(img_emb, txt_emb).item())

    # ── Zero-shot classification ────────────────────────────────────────────────
    def classify(
        self,
        image: str | Path | Image.Image,
        labels: list[str],
        prompt_template: str = "a photo of {label}",
    ) -> list[tuple[str, float]]:
        """Zero-shot classification: chọn label khớp nhất với ảnh.

        Args:
            image:            Ảnh cần phân loại.
            labels:           Danh sách nhãn (ví dụ: ["a cat", "a dog"]).
            prompt_template:  Template caption. Dùng {label} làm placeholder.

        Returns:
            Danh sách (label, score) đã sắp xếp từ cao → thấp.
        """
        img_emb = self.encode_image(image).unsqueeze(0)  # (1, proj_dim)
        prompts = [prompt_template.format(label=l) for l in labels]
        txt_embs = self.encode_texts(prompts)            # (N, proj_dim)
        scores = (img_emb @ txt_embs.T).squeeze(0)      # (N,)
        probs = F.softmax(scores * self.model.temperature.cpu(), dim=0)
        results = sorted(zip(labels, probs.tolist()), key=lambda x: -x[1])
        return results

    # ── Image retrieval ────────────────────────────────────────────────────────
    def retrieve_images(
        self,
        query_text: str,
        image_paths: list[str | Path],
        top_k: int = 5,
    ) -> list[tuple[str | Path, float]]:
        """Tìm top-k ảnh khớp nhất với câu query text.

        Args:
            query_text:  Câu mô tả cần tìm (tiếng Anh).
            image_paths: Danh sách đường dẫn ảnh.
            top_k:       Số lượng kết quả trả về.

        Returns:
            Danh sách (path, score) đã sắp xếp, score cao nhất đầu tiên.
        """
        txt_emb = self.encode_text(query_text).unsqueeze(0)     # (1, proj_dim)
        img_embs = self.encode_images(image_paths)               # (N, proj_dim)
        scores = (txt_emb @ img_embs.T).squeeze(0)              # (N,)
        top_idx = scores.argsort(descending=True)[:top_k]
        return [(image_paths[i], float(scores[i])) for i in top_idx]


# ── CLI ────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="NanoClip Inference Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", default=str(DEFAULT_CHECKPOINT),
        help="Đường dẫn file .pt checkpoint (default: checkpoint_epoch019.pt)"
    )
    parser.add_argument(
        "--device", default=None,
        help="Device: 'cuda', 'cpu', hoặc để trống cho auto-detect"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # encode-image
    p_img = sub.add_parser("encode-image", help="Encode ảnh thành embedding vector")
    p_img.add_argument("--image", required=True, help="Đường dẫn file ảnh")

    # encode-text
    p_txt = sub.add_parser("encode-text", help="Encode text thành embedding vector")
    p_txt.add_argument("--text", required=True, help="Câu text cần encode")

    # similarity
    p_sim = sub.add_parser("similarity", help="Tính cosine similarity ảnh-text")
    p_sim.add_argument("--image", required=True)
    p_sim.add_argument("--text", required=True)

    # classify
    p_cls = sub.add_parser("classify", help="Zero-shot classification")
    p_cls.add_argument("--image", required=True)
    p_cls.add_argument("--labels", nargs="+", required=True, help="Danh sách nhãn")
    p_cls.add_argument(
        "--template", default="a photo of {label}",
        help="Template caption (dùng {label} làm placeholder)"
    )

    # retrieve
    p_ret = sub.add_parser("retrieve", help="Tìm ảnh khớp nhất với query text")
    p_ret.add_argument("--query", required=True, help="Câu query text")
    p_ret.add_argument("--images", nargs="+", required=True, help="Danh sách ảnh")
    p_ret.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    # Load model
    model = NanoClipInference(checkpoint=args.checkpoint, device=args.device)

    if args.command == "encode-image":
        emb = model.encode_image(args.image)
        print(f"\nImage embedding shape: {emb.shape}")
        print(f"First 8 values: {emb[:8].tolist()}")

    elif args.command == "encode-text":
        emb = model.encode_text(args.text)
        print(f"\nText embedding shape: {emb.shape}")
        print(f"First 8 values: {emb[:8].tolist()}")

    elif args.command == "similarity":
        score = model.similarity(args.image, args.text)
        print(f"\nCosine similarity: {score:.4f}")
        print(f"Interpretation: {'High' if score > 0.3 else 'Medium' if score > 0.15 else 'Low'} relevance")

    elif args.command == "classify":
        results = model.classify(args.image, args.labels, args.template)
        print(f"\nZero-shot Classification Results:")
        print(f"{'Rank':<6} {'Label':<40} {'Score':<10}")
        print("-" * 60)
        for i, (label, score) in enumerate(results, 1):
            marker = "★" if i == 1 else " "
            print(f"{marker} {i:<4} {label:<40} {score:.4f}")

    elif args.command == "retrieve":
        results = model.retrieve_images(args.query, args.images, args.top_k)
        print(f"\nTop-{args.top_k} Images for query: \"{args.query}\"")
        print(f"{'Rank':<6} {'Score':<10} Path")
        print("-" * 70)
        for i, (path, score) in enumerate(results, 1):
            marker = "★" if i == 1 else " "
            print(f"{marker} {i:<4} {score:.4f}    {path}")


if __name__ == "__main__":
    main()
