import os

from contextlib import nullcontext
from glob import glob
import json
import random
from tqdm import tqdm
import argparse

import pandas as pd
import numpy as np
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from datasets import Dataset, load_dataset, concatenate_datasets


import torch
import torch.nn as nn
from torch.nn import functional as F
import transformers

from grader_utils.parse_utils import parse_answer
from constants import *

### 核心功能说明 ###
# Power Sampling: 从幂分布 p^{alpha} 中采样，其中 p 是基础模型的概率分布
#
# 核心思想：
#   - 通过对基础模型的概率分布取幂（p^α），实现"分布锐化"效果
#   - 放大高概率答案与低概率答案之间的差距
#   - 无需额外训练即可激发基础模型的推理能力
#
# 参数说明：
#   - alpha (α): 幂参数，α > 1 用于锐化分布
#   - temperature: 代码中传入的是 1/α（默认 0.25，对应 α=4）
#   - mcmc_power_samp: 使用 MCMC 方法实现从 p^α 分布中采样
#
# 算法对比：
#   - 幂分布采样: 对整个序列的联合概率取幂，全局优化
#   - 低温采样: 逐步对每个词元的条件概率取幂，贪婪策略
### 


class AutoregressiveSampler:
    """
    自回归采样器：封装语言模型，提供逐词元生成功能

    作用：
        - 封装 Hugging Face 的语言模型
        - 提供 next_token 方法用于获取下一个词元的概率分布
        - 处理上下文长度限制（通过 block_size）

    属性：
        model: Hugging Face 的语言模型
        tokenizer: 对应的分词器
        device: 运行设备（CPU/CUDA）
        block_size: 模型支持的最大上下文长度
    """
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.block_size = self.model.config.max_position_embeddings

    @torch.no_grad()
    def next_token(self, prefix):
        """
        计算给定前缀后下一个词元的对数概率分布

        参数：
            prefix: List[int] - 词元ID序列（前缀）

        返回：
            torch.Tensor - 所有可能词元的对数概率分布 log(p(x_t | x_{<t}))

        实现细节：
            1. 如果前缀超过模型最大长度，只保留最后 block_size 个词元
            2. 通过模型前向传播获取 logits
            3. 应用 softmax 归一化后取对数
        """
        device = self.device
        torch_prefix = torch.tensor([prefix], dtype=torch.long, device=device)
        # 如果前缀太长，只保留最后 block_size 个词元（滑动窗口）
        prefix_cond = torch_prefix if torch_prefix.size(1) <= self.block_size else torch_prefix[:, -self.block_size:]
        output = self.model(prefix_cond)
        logits = output.logits
        logits = logits[0, -1, :]  # 只取最后一个位置的 logits
        probs = F.softmax(logits, dim=-1)  # 归一化为概率分布
        return torch.log(probs)  # 返回对数概率


# ============================================================================
# 辅助函数：概率分布操作
# ============================================================================

def normalize(dist):
    """
    归一化分布：将 logits 转换为概率分布

    参数：
        dist: torch.Tensor - 未归一化的 logits

    返回：
        torch.Tensor - 归一化后的概率分布（和为1）
    """
    probs = F.softmax(dist, dim=-1)
    return probs

def dist_product(logit_p, logit_q):
    """
    计算两个分布的乘积（在 log 空间中即为相加）

    数学原理：log(p * q) = log(p) + log(q)

    参数：
        logit_p: torch.Tensor - 第一个分布的 log-probabilities
        logit_q: torch.Tensor - 第二个分布的 log-probabilities

    返回：
        torch.Tensor - 乘积分布的 log-probabilities
    """
    return logit_p+logit_q

def dist_temp_scale(logit_p, temp):
    """
    温度缩放：实现分布的幂运算 p^(1/τ)

    数学原理：log(p^(1/τ)) = (1/τ) * log(p)

    参数：
        logit_p: torch.Tensor - 原始分布的 log-probabilities
        temp: float - 温度参数 τ

    返回：
        torch.Tensor - 缩放后的 log-probabilities

    说明：
        - temp < 1: 锐化分布（降低熵，更确定性）
        - temp > 1: 平滑分布（增加熵，更随机性）
        - temp = 1: 不变
    """
    return logit_p * torch.tensor(1 / temp, dtype=logit_p.dtype, device=logit_p.device)

# ============================================================================
# 提议分布生成器：低温采样
# ============================================================================

def naive_temp(p : AutoregressiveSampler, context, temp, seq_len):
    """
    低温采样：作为 MCMC 的提议分布 (proposal distribution)

    功能：
        从给定的上下文（context）开始，使用低温采样生成指定长度的序列

    参数：
        p: AutoregressiveSampler - 基础模型采样器
        context: List[int] - 输入上下文（已编码的词元序列）
        temp: float - 温度参数（1/α），控制采样的随机性
        seq_len: int - 目标序列的总长度（包括 context）

    返回：
        prop: List[int] - 生成的完整序列（长度为 seq_len）
        log_probs_norm: List[float] - 提议分布下的对数概率 log q(x|context)
        log_probs_unnorm: List[float] - 目标分布下的对数概率 log p^α(x|context)

    实现细节：
        1. 使用 HuggingFace 的 generate 函数进行采样
        2. 同时记录两种概率：
           - log_probs_norm: 经过温度缩放后的概率（提议分布 q）
           - log_probs_unnorm: 原始概率的 1/temp 次幂（目标分布 p^α）
        3. 这两种概率在 MCMC 接受率计算中都会用到

    注意：
        虽然叫 "naive"，但这个函数是整个算法的关键组件
        它提供了一个易于采样的提议分布，让 MCMC 能够高效探索样本空间
    """
    c = len(context)
    device = p.device
    tokenizer = p.tokenizer
    input_ids = torch.tensor([context], dtype=torch.long, device=device)

    # 使用 HuggingFace 的 generate 函数进行低温采样
    output = p.model.generate(
        input_ids=input_ids,
        max_new_tokens=seq_len - c,  # 只生成新的词元
        do_sample=True,               # 启用采样（而非贪婪解码）
        temperature=temp,             # 温度参数
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_scores=True,           # 返回每步的分数（缩放后的 logits）
        output_logits=True,           # 返回每步的原始 logits
    )

    # 提取 logits 和 scores
    unscaled_logits = torch.stack(output.logits, dim=0)  # 原始 logits
    scaled_logits = torch.stack(output.scores, dim=0)    # 经过温度缩放的 logits
    tokens = output.sequences[0][c:]  # 新生成的词元（去除输入部分）
    prop = output.sequences[0].tolist()  # 完整序列

    assert len(tokens) == unscaled_logits.shape[0] == scaled_logits.shape[0]

    # 获取每个生成词元的索引
    idx = tokens.view(unscaled_logits.shape[0], 1, 1)

    # 计算两种对数概率：
    # 1. log_probs_unnorm: log p^α(token) = (1/temp) * log p(token)
    #    这是目标分布 p^α 下的概率
    log_probs_unnorm = (1/temp * torch.gather(F.log_softmax(unscaled_logits, dim=-1), -1, idx)).view(-1).tolist()

    # 2. log_probs_norm: log q(token)
    #    这是提议分布 q（经过温度缩放）下的概率
    log_probs_norm = torch.gather(F.log_softmax(scaled_logits, dim=-1), -1, idx).view(-1).tolist()

    assert len(tokens) == len(log_probs_unnorm) == len(log_probs_norm)

    return prop, log_probs_norm, log_probs_unnorm

# ============================================================================
# 特殊情况：α → ∞ 的幂采样（最大化采样）
# ============================================================================

def max_swap(p : AutoregressiveSampler, context, temp, mcmc_steps, max_new_tokens, block_num=16):
    """
    极限情况的幂采样：α → ∞ (即贪婪地选择最优序列)

    功能：
        当幂参数 α 趋向无穷大时，p^α 分布会将所有概率质量集中在最高概率的序列上
        这个函数实现了这种极限情况，通过 MCMC 寻找最优序列

    参数：
        p: AutoregressiveSampler - 基础模型采样器
        context: List[int] - 输入上下文
        temp: float - 提议分布的温度参数
        mcmc_steps: int - 每个块的 MCMC 迭代次数
        max_new_tokens: int - 总共生成的词元数
        block_num: int - 分块数量（默认16）

    返回：
        gen: List[int] - 生成的序列
        log_probs_norm: List[float] - 提议分布下的概率
        log_probs_unnorm: List[float] - 目标分布下的概率
        acceptance_ratio: float - 接受率

    与 mcmc_power_samp 的区别：
        - 接受条件：log_r > 0（即只接受更好的序列）
        - 相当于爬山算法 (Hill Climbing)
        - 确定性更强，探索性更弱
    """
    c = len(context)
    print(f'Temp: {temp}')
    gen = []
    if context is not None:
        gen = context.copy()
    log_probs_norm = []
    log_probs_unnorm = []

    print(max_new_tokens)
    assert max_new_tokens % block_num == 0
    jump_size = int(max_new_tokens // block_num)
    print(jump_size)
    attempts = 0  # 总尝试次数
    acceptances = 0  # 接受次数

    # 外循环：分块生成
    for _ in tqdm(range(block_num)):
        # 生成新的一块
        gen, lp_norm, lp_unnorm = naive_temp(p, gen, temp=temp, seq_len=jump_size+len(gen))
        log_probs_norm.extend(lp_norm)
        log_probs_unnorm.extend(lp_unnorm)

        # 内循环：对当前块进行 MCMC 优化
        for _ in tqdm(range(mcmc_steps)):
            attempts+=1
            t = len(gen)
            idx = random.randint(c, t-1)  # 随机选择重采样位置

            # 生成提议序列
            prop, log_prob_prop, target_log_prob_prop = naive_temp(p, gen[:idx], temp=temp, seq_len=t)
            s = len(prop)
            assert(len(log_prob_prop) == s - idx)
            assert(len(target_log_prob_prop) == s - idx)

            # log_prob_cur 计算的是原始序列，断点idx之后的部分的概率（温度缩放）
            log_prob_cur = log_probs_norm.copy()[idx-c:s-c]
            # target_log_prob_cur 计算的是原始序列，断点idx之后的部分的概率（未缩放+α次幂）
            target_log_prob_cur = log_probs_unnorm.copy()[idx-c:s-c]

            # 计算接受概率（注意：这里只看目标分布的概率差）
            
            log_r = sum(target_log_prob_prop) - sum(target_log_prob_cur)

            # α → ∞ 的接受条件：只接受更好的（贪婪）
            if log_r > 0:
                acceptances+=1
                gen = prop.copy()
                log_probs_norm[idx-c:] = log_prob_prop.copy()
                log_probs_unnorm[idx-c:] = target_log_prob_prop.copy()

                del prop
                del log_prob_prop
                del target_log_prob_cur

        # 提前终止：如果遇到 EOS token
        if p.tokenizer.eos_token_id in gen:
            eos_idx = gen.index(p.tokenizer.eos_token_id)
            gen = gen[:eos_idx + 1]
            log_probs_norm = log_probs_norm[:eos_idx + 1]
            log_probs_unnorm = log_probs_unnorm[:eos_idx + 1]
            acceptance_ratio = acceptances/attempts
            return gen, log_probs_norm, log_probs_unnorm, acceptance_ratio

    acceptance_ratio = acceptances/attempts
    return gen, log_probs_norm, log_probs_unnorm, acceptance_ratio

# ============================================================================
# 核心算法：基于自回归 MCMC 的幂采样
# ============================================================================

def mcmc_power_samp(p : AutoregressiveSampler, context, temp, mcmc_steps, max_new_tokens, block_num=16):
    """
    ⭐ Power Sampling 的核心实现：使用自回归 MCMC 从幂分布 p^α 中采样

    论文对应：Algorithm 2 - Power Sampling with Autoregressive MCMC

    核心思想：
        1. 目标分布：π(x) ∝ p(x)^α，其中 α = 1/temp
        2. 分块渐进：将长度 T 的序列分成 block_num 个块，逐块生成并优化
        3. MCMC 采样：在每个块内，使用 Metropolis-Hastings 算法进行采样

    参数：
        p: AutoregressiveSampler - 基础模型（未经 RL 训练的预训练模型）
        context: List[int] - 输入上下文（已编码的词元序列）
        temp: float - 温度参数 = 1/α
                      例如：temp=0.25 表示 α=4，即从 p^4 分布中采样
        mcmc_steps: int - 每个块的 MCMC 迭代次数
                          推荐值：10-20（平衡质量和效率）
        max_new_tokens: int - 总共生成的词元数（必须是 block_num 的倍数）
        block_num: int - 分块数量（默认16）
                         jump_size = max_new_tokens / block_num

    返回：
        gen: List[int] - 生成的完整序列（包括 context）
        log_probs_norm: List[float] - 提议分布 q 下的对数概率序列
        log_probs_unnorm: List[float] - 目标分布 p^α 下的对数概率序列
        acceptance_ratio: float - MCMC 接受率（用于监控采样质量）

    算法流程（对应论文 Algorithm 2）：

    第1阶段 - 分块生成（第178-181行）：
        for k = 1 to block_num:
            1. 使用 naive_temp 生成长度为 jump_size 的新块
            2. 将新块附加到已有序列 gen 后面
            3. 进入第2阶段优化当前完整序列

    第2阶段 - MCMC 优化（第183-204行）：
        for i = 1 to mcmc_steps:
            1. 随机选择重采样位置 idx ∈ [c, t-1]
            2. 生成提议序列：从 gen[:idx] 重新生成后续部分
            3. 计算接受概率 A(x_prop, x_cur)
            4. 以概率 min(1, exp(log_r)) 接受或拒绝提议

    关键公式（第194行）- Metropolis-Hastings 接受率：
        log r = log p^α(x_prop) + log q(x_cur | x_prop)
                - log p^α(x_cur) - log q(x_prop | x_cur)

        其中：
        - p^α(x): 目标分布（未归一化）
        - q(x' | x): 提议分布（从 x 生成 x' 的概率）

    实现细节：
        1. 两种概率的记录：
           - log_probs_norm: 提议分布概率（用于计算 q）
           - log_probs_unnorm: 目标分布概率（用于计算 p^α）

        2. 提议分布的对称性：
           由于使用相同的 naive_temp，正向和反向提议概率需要显式计算
           这就是为什么接受率公式中有四项

        3. 对数空间计算：
           避免数值下溢，所有概率运算在对数空间进行

        4. 提前终止：
           如果生成了 EOS token，提前返回

    性能指标：
        - 计算成本：E_tokens ≈ (N_MCMC * T^2) / (4B)
        - 理想接受率：20%-50%
        - 接受率过低：考虑增大 temp 或增加 mcmc_steps
        - 接受率过高：考虑减小 temp（增大 α）

    与其他方法对比：
        vs. 低温采样：
            ✅ 全局优化（而非贪婪）
            ✅ 保持多样性
            ❌ 计算成本更高

        vs. RL 微调：
            ✅ 无需训练
            ✅ 不损失多样性
            ❌ 推理时计算成本高

    使用示例：
        ```python
        gen, _, _, accept_ratio = mcmc_power_samp(
            p=autoreg_sampler,
            context=input_ids,
            temp=0.25,        # α=4
            mcmc_steps=10,
            max_new_tokens=3072,
            block_num=16
        )
        print(f"接受率: {accept_ratio:.2%}")
        ```
    """
    c = len(context)  # 上下文长度（固定不变的部分）
    print(f'alpha: {1/temp}')  # 打印幂参数 α
    gen = []
    if context is not None:
        gen = context.copy()
    log_probs_norm = []    # 存储提议分布 q 下的对数概率
    log_probs_unnorm = []  # 存储目标分布 p^α 下的对数概率

    print(max_new_tokens)
    assert max_new_tokens % block_num == 0  # 确保可以整除
    jump_size = int(max_new_tokens // block_num)  # 每个块的大小
    print(jump_size)
    attempts = 0     # 总尝试次数（用于计算接受率）
    acceptances = 0  # 成功接受次数

    # ========================================================================
    # 外循环：分块渐进式生成
    # 对应论文 Algorithm 2 第 3-10 行
    # ========================================================================
    for block_idx in tqdm(range(block_num), desc="生成块"):
        # --------------------------------------------------------------------
        # 第1步：生成新的块（初始化）
        # 对应论文 Algorithm 2 第 3 行
        # --------------------------------------------------------------------
        # 使用提议分布 q（低温采样）生成长度为 jump_size 的新块
        # gen 会被更新为包含新块的完整序列
        gen, lp_norm, lp_unnorm = naive_temp(p, gen, temp=temp, seq_len=jump_size+len(gen))
        log_probs_norm.extend(lp_norm)      # 记录 q 概率
        log_probs_unnorm.extend(lp_unnorm)  # 记录 p^α 概率

        # --------------------------------------------------------------------
        # 第2步：MCMC 迭代优化当前序列
        # 对应论文 Algorithm 2 第 4-9 行
        # --------------------------------------------------------------------
        for mcmc_iter in tqdm(range(mcmc_steps), desc="MCMC优化", leave=False):
            attempts += 1
            t = len(gen)  # 当前序列长度

            # ----------------------------------------------------------------
            # 第2.1步：随机选择重采样起点
            # 对应论文 Algorithm 2 第 5 行
            # ----------------------------------------------------------------
            # 从 [c, t-1] 区间均匀随机选择一个位置 idx
            # c 是上下文长度（不能修改的部分）
            # idx 之前的部分保留，之后的部分重新生成
            idx = random.randint(c, t-1)

            # ----------------------------------------------------------------
            # 第2.2步：生成提议序列
            # 对应论文 Algorithm 2 第 6 行
            # ----------------------------------------------------------------
            # 从 gen[:idx] 开始，重新生成一个长度为 t 的序列
            # 这就是"提议" (proposal) x_prop
            prop, log_prob_prop, target_log_prob_prop = naive_temp(
                p, gen[:idx], temp=temp, seq_len=t
            )
            s = len(prop)
            assert(len(log_prob_prop) == s - idx)
            assert(len(target_log_prob_prop) == s - idx)

            # ----------------------------------------------------------------
            # 第2.3步：提取当前序列的对应部分概率
            # ----------------------------------------------------------------
            # 我们需要比较从 idx 位置开始的两段序列：
            # - 当前序列 gen[idx:] 的概率
            # - 提议序列 prop[idx:] 的概率
            log_prob_cur = log_probs_norm.copy()[idx-c:s-c]        # q(x_cur)
            target_log_prob_cur = log_probs_unnorm.copy()[idx-c:s-c]  # p^α(x_cur)

            # ----------------------------------------------------------------
            # 第2.4步：计算 MH 接受概率（核心公式）
            # 对应论文中的公式 A(x, x^i)
            # ----------------------------------------------------------------
            # Metropolis-Hastings 接受率的对数形式：
            #
            #   log r = log [p^α(x_prop) * q(x_cur | x_prop)]
            #           - log [p^α(x_cur) * q(x_prop | x_cur)]
            #
            # 展开得到：
            #   log r = log p^α(x_prop) + log q(x_cur | x_prop)
            #           - log p^α(x_cur) - log q(x_prop | x_cur)
            #
            # 变量对应关系：
            #   log p^α(x_prop)      ← sum(target_log_prob_prop)
            #   log q(x_cur | x_prop) ← sum(log_prob_cur)
            #   log p^α(x_cur)       ← sum(target_log_prob_cur)
            #   log q(x_prop | x_cur) ← sum(log_prob_prop)
            #
            # 这个公式的物理意义：
            # - 分子：提议序列在目标分布下的质量 × 回到当前序列的容易程度
            # - 分母：当前序列在目标分布下的质量 × 生成提议序列的容易程度
            # - 如果 log_r > 0，说明提议序列更好，更倾向接受
            # - 如果 log_r < 0，仍有概率接受（保持多样性）
            log_r = sum(target_log_prob_prop) + sum(log_prob_cur) \
                    - sum(target_log_prob_cur) - sum(log_prob_prop)

            # ----------------------------------------------------------------
            # 第2.5步：接受/拒绝决策
            # 对应论文 Algorithm 2 第 7-8 行
            # ----------------------------------------------------------------
            # 以概率 min(1, exp(log_r)) 接受提议序列
            # np.random.rand() 生成 [0,1) 均匀分布随机数
            if np.random.rand() < np.exp(log_r):
                acceptances += 1
                # 接受提议：更新序列和概率
                gen = prop.copy()
                log_probs_norm[idx-c:] = log_prob_prop.copy()
                log_probs_unnorm[idx-c:] = target_log_prob_prop.copy()

                # 释放内存
                del prop
                del log_prob_prop
                del target_log_prob_cur
            # else: 拒绝提议，保持当前序列不变

        # --------------------------------------------------------------------
        # 第3步：检查是否提前终止
        # --------------------------------------------------------------------
        # 如果遇到 EOS (End Of Sequence) token，截断序列并提前返回
        if p.tokenizer.eos_token_id in gen:
            eos_idx = gen.index(p.tokenizer.eos_token_id)
            gen = gen[:eos_idx + 1]
            log_probs_norm = log_probs_norm[:eos_idx + 1]
            log_probs_unnorm = log_probs_unnorm[:eos_idx + 1]
            acceptance_ratio = acceptances/attempts
            return gen, log_probs_norm, log_probs_unnorm, acceptance_ratio

    # ========================================================================
    # 返回最终结果
    # ========================================================================
    acceptance_ratio = acceptances/attempts
    return gen, log_probs_norm, log_probs_unnorm, acceptance_ratio


# ============================================================================
# 辅助函数：提示词格式化
# ============================================================================

def format_prompt(question, model, tokenizer, cot=True):
    """
    根据不同的模型类型格式化输入提示词

    参数：
        question: str - 问题文本
        model: str - 模型类型标识符
                     可选值：["qwen", "qwen_math", "qwen_math_grpo", "phi_grpo", "phi", "tulu"]
        tokenizer: AutoTokenizer - 对应模型的分词器
        cot: bool - 是否启用链式思考 (Chain-of-Thought) 提示
                    True: 添加 "Let's think step by step" 引导
                    False: 直接回答

    返回：
        format_str: str - 格式化后的提示词字符串

    模型分类：
        1. 基础模型（qwen, qwen_math）：
           - 直接拼接 PROMPT + question + COT/BASE
           - 不使用 chat template

        2. 经过 GRPO/DPO 训练的模型（qwen_math_grpo, phi_grpo）：
           - 使用 chat template 格式化
           - 以用户-助手对话形式组织

        3. 指令微调模型（phi, tulu）：
           - 使用 chat template
           - 添加生成提示（add_generation_prompt=True）

    常量说明（定义在 constants.py）：
        PROMPT: 系统提示或任务描述
        COT: "Let's think step by step" 等思考引导
        BASE: 直接回答的提示
    """
    if model == "qwen":
        format_str = PROMPT + question
        if cot:
            format_str+=COT
        else:
            format_str+=BASE

    elif model == "qwen_math":
        format_str = PROMPT + question
        if cot:
            format_str+=COT
        else:
            format_str+=BASE

    elif model == "qwen_math_grpo":
        content_str = PROMPT + question
        if cot:
            content_str+=COT
        else:
            content_str+=BASE
        answer_context = [{"role": "user", "content": content_str}]
        format_str = tokenizer.apply_chat_template(answer_context, tokenize=False, add_generation_prompt=True)

    elif model == "phi_grpo":
        content_str = PROMPT + question
        if cot:
            content_str+=COT
        else:
            content_str+=BASE
        answer_context = [{"role": "user", "content": content_str}]
        format_str = tokenizer.apply_chat_template(answer_context, tokenize=False, add_generation_prompt=True)

    elif model == "phi":
        content_str = PROMPT + question
        if cot:
            content_str+=COT
        else:
            content_str+=BASE
        answer_context = [{"role": "user", "content": content_str}]
        format_str = tokenizer.apply_chat_template(answer_context, tokenize=False, add_generation_prompt=True)

    elif model == "tulu":
        content_str = PROMPT + question
        if cot:
            content_str+=COT
        else:
            content_str+=BASE
        answer_context = [{"role": "user", "content": content_str}]
        format_str = tokenizer.apply_chat_template(answer_context, tokenize=False, add_generation_prompt=True)

    return format_str
