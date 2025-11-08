import torch
import torch.nn.functional as F
import math


# ============================================================================
# 方向4：Gumbel-Power混合采样
# ============================================================================

def add_gumbel_noise_power(logits, alpha=4.0, temperature=0.0):
    """
    方向4 - 方案1：仅在采样时使用幂分布（置信度保持原始分布）
    在应用 Gumbel 噪声之前先进行 logits 的幂缩放

    数学原理：
        softmax(α·logits) = [softmax(logits)]^α (重新归一化后)
        即：在 logits 空间线性缩放等价于在概率空间幂运算

    Returns:
        scaled_logits_with_noise: [batch, seq_len, vocab_size] - 用于 argmax 的值

    """
    scaled_logits = alpha * logits

    if temperature == 0:
        return scaled_logits

    # 使用 float64 提高数值精度（参考 arXiv:2409.02908）
    scaled_logits = scaled_logits.to(torch.float64)
    noise = torch.rand_like(scaled_logits, dtype=torch.float64)

    # Gumbel 噪声：(-log U)^τ
    gumbel_noise = (- torch.log(noise)) ** temperature

    # 组合：exp(α * logits) / Gumbel^τ
    return scaled_logits.exp() / gumbel_noise






