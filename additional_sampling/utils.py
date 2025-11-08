import torch
import torch.nn.functional as F
import math
import random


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


# ============================================================================
# 方向2：时间步自适应幂参数
# ============================================================================

def adaptive_alpha_schedule(step, total_steps, alpha=4.0, alpha_min=1.5, alpha_max=5.0, schedule='fixed'):
    """
    方向2：时间步自适应幂参数调度

    Args:
        step: 当前步骤 (0 到 total_steps-1)
        total_steps: 总步数
        alpha: fixed 模式的固定值（兼容方向4）
        alpha_min: 最小 α（调度起点）
        alpha_max: 最大 α（调度终点）
        schedule: 'fixed', 'linear', 'cosine', 'exponential'

    Returns:
        当前步骤的 α 值
    """
    if schedule == 'fixed':
        return alpha

    t = step / (total_steps - 1) if total_steps > 1 else 0

    if schedule == 'linear':
        return alpha_min + (alpha_max - alpha_min) * t
    elif schedule == 'cosine':
        return alpha_min + (alpha_max - alpha_min) * (1 - math.cos(math.pi * t)) / 2
    elif schedule == 'exponential':
        lambda_param = 2.0
        return alpha_min + (alpha_max - alpha_min) * (math.exp(lambda_param * t) - 1) / (math.exp(lambda_param) - 1)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


