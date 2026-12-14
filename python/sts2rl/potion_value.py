"""单瓶战斗的额外省血预测器。推理只需要公开特征和小模型参数。"""
from __future__ import annotations

import torch
from torch import nn


class PotionValue(nn.Module):
    """输入按训练集统计量归一化。输出立即使用相对保留/延迟的预期省血，未扣本瓶成本。"""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.layers = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Dropout(0.12),
                                    nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.layers(((x - self.mean) / self.scale).clamp(-6, 6)).squeeze(-1)

    @torch.inference_mode()
    def predict(self, values):
        return float(self(torch.as_tensor(values, dtype=torch.float32)).item())


def load_potion_value(path, feature_names):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != 1 or tuple(saved["features"]) != tuple(feature_names):
        raise ValueError("药水模型格式或特征顺序不符")
    net = PotionValue(len(feature_names))
    net.load_state_dict(saved["state"], strict=True)
    return net.eval(), saved["config"]
