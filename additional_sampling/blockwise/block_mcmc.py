import sys
import os
import torch
import numpy as np
import torch.nn.functional as F
import random
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from transformers import AutoTokenizer, AutoModel
from additional_sampling.utils import add_gumbel_noise_power
from additional_sampling.blockwise.power_generate import get_num_transfer_tokens



def compute_per_token_logps(logits, tokens, start_idx, end_idx, mcmc_alpha=4.0, tokenizer=None, verbose=False):
    """
    从已有的logits中计算per-token对数概率（norm和unnorm版本）

    参考 power_samp_utils.py:naive_temp 的实现方式

    Args:
        logits: 模型输出的logits [batch, seq_len, vocab_size]
        tokens: 目标token序列 [batch, seq_len]
        start_idx: 区间起点
        end_idx: 区间终点
        mcmc_alpha: 目标分布的幂参数（用于unnorm版本）
        tokenizer: tokenizer用于解码输出
        verbose: 是否打印详细信息

    Returns:
        log_probs_norm: 提议分布q的对数概率 (list of float, 长度=end_idx-start_idx)
        log_probs_unnorm: 目标分布p^α的对数概率 (list of float, 长度=end_idx-start_idx)

    数学原理:
        norm版 (提议分布q):   log q(token) = log_softmax(logits)[token_idx]
        unnorm版 (目标分布p^α): log p^α(token) = log_softmax(α * logits)[token_idx]
    """
    # 提取区间的logits和tokens
    block_logits = logits[:, start_idx:end_idx, :]  # [batch, block_len, vocab]
    block_tokens = tokens[:, start_idx:end_idx]     # [batch, block_len]

    # 打印tokens的解码结果
    if verbose and tokenizer is not None:
        decoded_tokens = tokenizer.batch_decode(block_tokens, skip_special_tokens=True)
        print(f"[compute_per_token_logps] Decoded tokens [{start_idx}:{end_idx}]: {decoded_tokens}")

    # 准备索引用于gather操作
    idx_tensor = block_tokens.unsqueeze(-1)  # [batch, block_len, 1]

    # 计算norm版（提议分布q，alpha=1.0）
    # 对应 power_samp_utils.py:215行
    log_probs_norm = torch.gather(
        F.log_softmax(block_logits, dim=-1), -1, idx_tensor
    ).squeeze(-1).view(-1).tolist()

    # 计算unnorm版（目标分布p^α）
    # 对应 power_samp_utils.py:211行的 (1/temp) * log_softmax(unscaled_logits)
    # 等价于 log_softmax(α * logits)
    log_probs_unnorm = torch.gather(
        F.log_softmax(mcmc_alpha * block_logits, dim=-1), -1, idx_tensor
    ).squeeze(-1).view(-1).tolist()

    
    return log_probs_norm, log_probs_unnorm

# ============================================================================
# 块级MCMC精炼的辅助函数
# ============================================================================

def generate_proposal(model, x_current, idx, block_end, mcmc_alpha=4.0,
                     mcmc_temperature=0.0, mask_id=126336, tokenizer=None,
                     steps=None, remasking='low_confidence_power', attention_mask=None, verbose=False):
    """
    生成提议序列（迭代去噪）

    参考 generate() 函数的迭代去噪流程

    Args:
        model: DLLM模型
        x_current: 当前序列 [batch, seq_len]
        idx: 重采样起点
        block_end: 块结束位置
        mcmc_alpha: 目标分布的幂参数（用于计算unnorm概率）
        mcmc_temperature: 采样温度
        mask_id: mask token ID
        tokenizer: tokenizer用于解码输出
        steps: 迭代去噪步数（如果为None，则使用单步）
        remasking: 重掩码策略
        attention_mask: attention mask
        verbose: 是否打印详细信息

    Returns:
        x_proposal: 提议序列 [batch, seq_len]
        log_probs_norm: 提议分布q的对数概率 (list)
        log_probs_unnorm: 目标分布p^α的对数概率 (list)

    流程参考 generate() 函数的迭代去噪部分
    """
    # 1. 掩码idx之后的部分
    x_proposal = x_current.clone()
    x_proposal[:, idx:block_end] = mask_id
    
    # 如果没有指定steps，使用单步预测
    if steps is None:
        steps = 1
    steps = block_end - idx
    
    # 计算需要转移的token数量
    block_mask_index = (x_proposal[:, idx:block_end] == mask_id)
    num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
    
    if verbose:
        print(f"[generate_proposal] Starting iterative denoising from idx={idx} to {block_end}, steps={steps}")
    
    # 2. 迭代去噪（参考generate函数的去噪循环）
    logits_last = None
    for i in range(steps):
        mask_index = (x_proposal == mask_id)
        
        # 模型前向传播
        with torch.no_grad():
            logits = model(x_proposal, attention_mask=attention_mask).logits
        
        # 使用alpha=1.0进行采样（提议分布）
        logits_with_noise = add_gumbel_noise_power(
            logits, alpha=1.0, temperature=mcmc_temperature
        )
        x0 = torch.argmax(logits_with_noise, dim=-1)
        
        # 计算置信度（使用power版本）
        if remasking == 'low_confidence_power':
            p = F.softmax(logits, dim=-1)
            x0_p = torch.squeeze(
                torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
            )
        elif remasking == 'low_confidence':
            p = F.softmax(logits, dim=-1)
            x0_p = torch.squeeze(
                torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
            )
        elif remasking == 'random':
            x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
        else:
            raise NotImplementedError(remasking)
        
        # 限制只在重采样区间内操作
        x0_p[:, :idx] = -np.inf
        x0_p[:, block_end:] = -np.inf
        
        x0 = torch.where(mask_index, x0, x_proposal)
        confidence = torch.where(mask_index, x0_p, -np.inf)
        
        # 选择高置信度的token进行转移
        transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
        for j in range(confidence.shape[0]):
            _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
            transfer_index[j, select_index] = True
        x_proposal[transfer_index] = x0[transfer_index]
        
        # 打印当前步骤的提议内容
        if verbose and tokenizer is not None:
            proposal_segment = x_proposal[:, idx:block_end]
            decoded_proposal = tokenizer.batch_decode(proposal_segment, skip_special_tokens=True)
            print(f"[generate_proposal] Step {i+1}/{steps}: {decoded_proposal}")
        
        # 保存最后一步的logits
        if i == steps - 1:
            logits_last = logits.clone()
    
    # 3. 计算per-token概率（norm和unnorm版本）
    log_probs_norm, log_probs_unnorm = compute_per_token_logps(
        logits_last, x_proposal, idx, block_end, mcmc_alpha=mcmc_alpha, tokenizer=tokenizer, verbose=verbose
    )

    return x_proposal, log_probs_norm, log_probs_unnorm


def mcmc_refine_current_block(model, x, logits_last, prompt_length, block_end,
                              n_mcmc_steps=5, mcmc_alpha=4.0, mcmc_temperature=0.0,
                              mask_id=126336, verbose=False, tokenizer=None,
                              proposal_steps=1, remasking='low_confidence_power', attention_mask=None):
    """
    对当前块进行MCMC精炼

    参考 power_samp_utils.py:322-549 的 mcmc_power_samp 函数

    Args:
        model: DLLM模型
        x: 当前序列 [batch, seq_len]（已完成去噪的块）
        logits_last: 去噪最后一步的logits [batch, seq_len, vocab_size]
        prompt_length: prompt长度
        block_end: 当前块结束位置
        n_mcmc_steps: MCMC迭代次数
        mcmc_alpha: 目标分布的幂参数
        mcmc_temperature: 采样温度
        mask_id: mask token ID
        proposal_steps: 提议序列的去噪步数
        remasking: 重掩码策略
        attention_mask: attention mask

    Returns:
        x_refined: 精炼后的序列 [batch, seq_len]
        acceptance_rate: 接受率 (float)

    算法流程对应 power_samp_utils.py:452-531的MCMC优化部分
    """
    # 打印初始块内容
    if verbose and tokenizer is not None:
        block_text = tokenizer.decode(x[0, prompt_length:block_end], skip_special_tokens=True)
        print(f"Initial block text: {block_text}")
    
    # 初始化：计算当前序列的per-token概率
    # 对应 power_samp_utils.py:423-424的初始化
    log_probs_current_norm, log_probs_current_unnorm = compute_per_token_logps(
        logits_last, x, prompt_length, block_end, mcmc_alpha=mcmc_alpha, tokenizer=tokenizer, verbose=verbose
    )
    # print(len(log_probs_current_norm))
    # print(len(log_probs_current_unnorm))
    # print(log_probs_current_norm)
    # print(log_probs_current_unnorm)
    acceptances = 0
    attempts = 0

    # MCMC迭代（对应 power_samp_utils.py:452-531）
    for _ in range(n_mcmc_steps):
        attempts += 1

        # 1. 随机选择重采样位置（对应 power_samp_utils.py:463）
        idx = random.randint(prompt_length, block_end - 1)

        # 2. 生成提议序列（使用迭代去噪）
        x_proposal, log_probs_prop_norm, log_probs_prop_unnorm = generate_proposal(
            model, x, idx, block_end, mcmc_alpha, mcmc_temperature, mask_id, tokenizer,
            steps=proposal_steps, remasking=remasking, attention_mask=attention_mask, verbose=verbose
        )

        # 3. 提取区间概率（对应 power_samp_utils.py:484-485）
        # 注意：需要调整索引，因为概率list是从prompt_length开始的
        offset = idx - prompt_length

        # 当前序列的区间概率（从idx开始到block_end）
        log_prob_cur_norm = log_probs_current_norm[offset:]
        log_prob_cur_unnorm = log_probs_current_unnorm[offset:]

        # 提议序列的区间概率（已经是从idx开始的，完整的）
        log_prob_prop_norm = log_probs_prop_norm
        log_prob_prop_unnorm = log_probs_prop_unnorm

        assert len(log_prob_cur_norm) == len(log_prob_prop_norm)
        assert len(log_prob_cur_unnorm) == len(log_prob_prop_unnorm)
        assert len(log_prob_cur_norm) == (block_end - idx)

        # 4. 计算MH接受率（对应 power_samp_utils.py:511-512）
        # log r = log[p^α(x') * q(x|x')] - log[p^α(x) * q(x'|x)]
        #       = log p^α(x') + log q(x|x') - log p^α(x) - log q(x'|x)
        log_r = (sum(log_prob_prop_unnorm) + sum(log_prob_cur_norm)
                - sum(log_prob_cur_unnorm) - sum(log_prob_prop_norm))

        # 5. 接受/拒绝决策（对应 power_samp_utils.py:520-530）
        # 使用min(1, exp(log_r))避免数值溢出
        accept_prob = min(1.0, np.exp(min(log_r, 0.0)))  # 限制log_r<=0来避免溢出
        
        if verbose:
            print(f"\nStep {_+1}: idx={idx}, log_r={log_r:.4f}, accept_prob={accept_prob:.4f}")
            if tokenizer is not None:
                # 打印提议序列的块内容
                prop_block_text = tokenizer.decode(x_proposal[0, prompt_length:block_end], skip_special_tokens=True)
                print(f"Proposal block: {prop_block_text}")
        
        if np.random.rand() < accept_prob:
            acceptances += 1
            x = x_proposal.clone()

            # 更新当前序列的概率（对应 power_samp_utils.py:524-525）
            # 将提议序列的概率插入到正确位置
            log_probs_current_norm[offset:] = log_probs_prop_norm
            log_probs_current_unnorm[offset:] = log_probs_prop_unnorm
            
            if verbose:
                print(f"===Step {_+1} Accepted===\n")
        elif verbose:
            print(f"===Step {_+1} Rejected===\n")

    acceptance_rate = acceptances / attempts if attempts > 0 else 0.0
    
    # 打印最终块内容
    if verbose and tokenizer is not None:
        final_block_text = tokenizer.decode(x[0, prompt_length:block_end], skip_special_tokens=True)
        print(f"\nFinal block text: {final_block_text}")
    
    return x, acceptance_rate



@ torch.no_grad()
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False,
             alpha=4.0, enable_block_mcmc=False, n_mcmc_steps=5, mcmc_alpha=4.0, mcmc_temperature=0.0, tokenizer=None, verbose=False):
    '''
    方向3.5：块级 MCMC 精炼的生成函数

    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence', 'random', 'low_confidence_power'.
        mask_id: The toke id of [MASK] is 126336.
        logits_eos_inf: Whether to set the logits of EOS token to -inf.
        confidence_eos_eot_inf: Whether to set the confidence of EOS and EoT token to -inf.
        alpha: 幂参数（用于采样）
        enable_block_mcmc: 是否启用块级 MCMC 精炼
        n_mcmc_steps: 每个块的 MCMC 迭代次数
        mcmc_alpha: MCMC 的幂参数
        mcmc_temperature: MCMC 采样温度
        verbose: 是否打印详细信息
    '''
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=model.device)], dim=-1)

    prompt_index = (x != mask_id)
    prompt_length = prompt.shape[1]

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt_length + num_block * block_length: prompt_length + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        # 阶段1：标准 DLLM 去噪
        logits_last = None
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, attention_mask=attention_mask).logits
                
                # 打印当前生成的内容
                if verbose and tokenizer is not None:
                    current_output = x[:, prompt_length:]
                    decoded_output = tokenizer.batch_decode(current_output, skip_special_tokens=True)
                    print(f"[generate] Block {num_block}, Step {i+1}/{steps}: {decoded_output}")

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise_power(logits, alpha=alpha, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            elif remasking == 'low_confidence_power':
                p = F.softmax(alpha * logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt_length + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

            # 保存最后一步的 logits（用于 MCMC）
            if i == steps - 1:
                logits_last = logits.clone()
                if verbose:
                    print(f"[generate] Saved logits_last shape: {logits_last.shape}")
        
        # 打印解码后的块内容
        if verbose and tokenizer is not None:
            block_start = prompt_length + num_block * block_length
            block_end_pos = prompt_length + (num_block + 1) * block_length
            decoded_block = tokenizer.decode(x[0, block_start:block_end_pos], skip_special_tokens=True)
            print(f"\n--- Block {num_block} Denoising Completed ---")
            print(f"[Block {num_block} after denoising]: {decoded_block}")
            print(f"--- Block {num_block} Denoising Completed ---\n")

        # 阶段2：块级 MCMC 精炼（可选）
        if enable_block_mcmc and logits_last is not None:
            block_end = prompt_length + (num_block + 1) * block_length

            if verbose:
                print(f"\n--- Block {num_block} MCMC Refinement ---")
            # 调用MCMC精炼函数
            batch_size = x.shape[0]
            acceptance_rates = []
            for b in range(batch_size):
                x_single, acceptance_rate = mcmc_refine_current_block(
                    model=model,
                    x=x[b:b+1, :],
                    logits_last=logits_last[b:b+1, :, :],
                    prompt_length=prompt_length,
                    block_end=block_end,
                    n_mcmc_steps=n_mcmc_steps,
                    mcmc_alpha=mcmc_alpha,
                    mcmc_temperature=mcmc_temperature,
                    mask_id=mask_id,
                    verbose=verbose,
                    tokenizer=tokenizer,
                    proposal_steps=steps,
                    remasking=remasking,
                    attention_mask=attention_mask[b:b+1, :] if attention_mask is not None else None
                )
                x[b:b+1, :] = x_single
                acceptance_rates.append(acceptance_rate)
            avg_acceptance_rate = sum(acceptance_rates) / batch_size

            # 打印调试信息
            if verbose:
                print(f"Average acceptance rate = {avg_acceptance_rate:.2%}")


    return x



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='/home/zhounan/models/models--GSAI-ML--LLaDA-8B-Instruct')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--gen_length', type=int, default=128)
    parser.add_argument('--block_length', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--cfg_scale', type=float, default=0.)
    parser.add_argument('--remasking', type=str, default='low_confidence_power')
    parser.add_argument('--alpha', type=float, default=4.0)
    parser.add_argument('--n_mcmc_steps', type=int, default=5)
    parser.add_argument('--mcmc_alpha', type=float, default=4.0)
    parser.add_argument('--mcmc_temperature', type=float, default=0.8)
    parser.add_argument('--verbose', action='store_true', help='是否打印详细信息')
    args = parser.parse_args()

    print(f"参数配置: model={args.model_path}, steps={args.steps}, gen_length={args.gen_length}, "
          f"block_length={args.block_length}, temperature={args.temperature}, cfg_scale={args.cfg_scale}, "
          f"remasking={args.remasking}, alpha={args.alpha}, n_mcmc_steps={args.n_mcmc_steps}, "
          f"mcmc_alpha={args.mcmc_alpha}, mcmc_temperature={args.mcmc_temperature}, verbose={args.verbose}")

    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    assert tokenizer.pad_token_id != 126336

    # prompts = ["Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?",
    #          "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages?",
    #          "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm?"]
    prompts = ["Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"]

    messages = [{"role": "user", "content": prompt} for prompt in prompts]
    prompts = [tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False) for message in messages]

    encoded_outputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    input_ids = encoded_outputs['input_ids'].to(args.device)
    attention_mask = encoded_outputs['attention_mask'].to(args.device)

    # 对比测试：不启用 vs 启用 MCMC
    print("\n" + "="*60)
    print("测试 1：不启用块级 MCMC（baseline）")
    print("="*60)

    out_baseline = generate(
        model, input_ids, attention_mask,
        steps=args.steps, gen_length=args.gen_length, block_length=args.block_length,
        temperature=args.temperature, cfg_scale=args.cfg_scale,
        remasking=args.remasking,
        alpha=args.alpha,
        enable_block_mcmc=False,
        tokenizer=tokenizer,
        verbose=args.verbose
    )

    output_baseline = tokenizer.batch_decode(out_baseline[:, input_ids.shape[1]:], skip_special_tokens=True)
    for idx, o in enumerate(output_baseline):
        print(f"\nPrompt {idx+1}:")
        print(o)
        print('-' * 50)

    print("\n" + "="*60)
    print(f"测试 2：启用块级 MCMC（n_mcmc_steps={args.n_mcmc_steps}, mcmc_alpha={args.mcmc_alpha}）")
    print("="*60)

    out_mcmc = generate(
        model, input_ids, attention_mask,
        steps=args.steps, gen_length=args.gen_length, block_length=args.block_length,
        temperature=args.temperature, cfg_scale=args.cfg_scale,
        remasking=args.remasking,
        alpha=args.alpha,
        enable_block_mcmc=True,
        n_mcmc_steps=args.n_mcmc_steps,
        mcmc_alpha=args.mcmc_alpha,
        mcmc_temperature=args.mcmc_temperature,
        tokenizer=tokenizer,
        verbose=args.verbose
    )

    output_mcmc = tokenizer.batch_decode(out_mcmc[:, input_ids.shape[1]:], skip_special_tokens=True)
    for idx, o in enumerate(output_mcmc):
        print(f"\nPrompt {idx+1}:")
        print(o)
        print('-' * 50)

    print("\n------测试完成------\n")
    print("对比结果：")
    print("-" * 50)
    for idx, (o1, o2) in enumerate(zip(output_baseline, output_mcmc)):
        print(f"Prompt {idx+1}:")
        print("-" * 20)
        print(f" 不启用 MCMC: {o1}")
        print("-" * 20)
        print(f"启用 MCMC: {o2}")
        print('-' * 20)

if __name__ == '__main__':
    main()
