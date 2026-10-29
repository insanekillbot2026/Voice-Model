"""Loads YOUR trained customer-state model (the folder saved by the Colab notebook) and scores audio."""
import json
import os

import numpy as np


class EmotionModel:
    def __init__(self, model_dir, device="cpu", window_seconds=3.0, sr=16000, max_windows=1, quantize=True):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"Trained model folder not found: {model_dir}\n"
                "Copy the 'customer_state_model' folder from Colab into models/ (see README).")
        if not os.path.exists(os.path.join(model_dir, "config.json")):
            raise FileNotFoundError(f"{model_dir} has no config.json. Is this the folder saved by trainer.save_model()?")

        self.torch = torch
        self.device = device
        self.sr = sr
        self.win = int(window_seconds * sr)
        self.max_windows = max_windows      # each window costs ~1.5 s on a 4-core CPU
        self.fe = AutoFeatureExtractor.from_pretrained(model_dir)
        self.model = AutoModelForAudioClassification.from_pretrained(model_dir).to(device).eval()
        if quantize and device == "cpu":     # int8 weights: about half the memory, same answers
            self.model = torch.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def predict(self, y):
        """Average the model's probabilities over the loudest `max_windows` windows of the turn."""
        y = np.asarray(y, dtype=np.float32)
        hop = self.win // 2
        chunks = [y[i:i + self.win] for i in range(0, max(1, len(y) - self.win + 1), hop)] or [y]
        if len(chunks) > self.max_windows:
            chunks = sorted(chunks, key=lambda c: -float(np.mean(c ** 2)))[:self.max_windows]
        probs = []
        for c in chunks:
            enc = self.fe(c, sampling_rate=self.sr, max_length=self.win, truncation=True,
                          padding="max_length", return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**enc).logits
            probs.append(self.torch.softmax(logits, -1)[0].cpu().numpy())
        p = np.mean(probs, axis=0)
        return {self.labels[i]: float(v) for i, v in enumerate(p)}


def model_info(model_dir):
    """Small summary of a trained model folder (no torch needed)."""
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    labels = [cfg["id2label"][str(i)] if str(i) in cfg["id2label"] else cfg["id2label"][i]
              for i in range(len(cfg["id2label"]))]
    return {"architecture": (cfg.get("architectures") or ["?"])[0], "labels": labels,
            "files": sorted(os.listdir(model_dir))}
