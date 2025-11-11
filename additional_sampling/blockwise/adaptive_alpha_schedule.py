import sys
import os
import torch
import numpy as np
import torch.nn.functional as F
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from transformers import AutoTokenizer, AutoModel
from additional_sampling.utils import add_gumbel_noise_power, adaptive_alpha_schedule
from additional_sampling.blockwise.power_generate import get_num_transfer_tokens

@ torch.no_grad()
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False,
             alpha=4.0, alpha_schedule='fixed', alpha_min=1.5, alpha_max=5.0):
    '''
    方向2：时间步自适应幂参数的生成函数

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
        alpha: fixed 模式的固定幂参数值
        alpha_schedule: 'fixed', 'linear', 'cosine', 'exponential'
        alpha_min: 最小幂参数（调度起点）
        alpha_max: 最大幂参数（调度终点）
    '''
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=model.device)], dim=-1)

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            # 计算当前步骤的自适应 alpha
            current_alpha = adaptive_alpha_schedule(i, steps, alpha, alpha_min, alpha_max, alpha_schedule)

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

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            # 使用动态 alpha 进行采样
            logits_with_noise = add_gumbel_noise_power(logits, alpha=current_alpha, temperature=temperature)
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
                # 置信度评分也使用动态 alpha
                p = F.softmax(current_alpha * logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='/home/zhounan/models/models--GSAI-ML--LLaDA-8B-Instruct')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--gen_length', type=int, default=128)
    parser.add_argument('--block_length', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=0.)
    parser.add_argument('--cfg_scale', type=float, default=0.)
    parser.add_argument('--remasking', type=str, default='low_confidence_power')
    parser.add_argument('--alpha', type=float, default=4.0)
    parser.add_argument('--alpha_min', type=float, default=1.5)
    parser.add_argument('--alpha_max', type=float, default=5.0)
    args = parser.parse_args()

    print(f"参数配置: model={args.model_path}, steps={args.steps}, gen_length={args.gen_length}, "
          f"block_length={args.block_length}, temperature={args.temperature}, cfg_scale={args.cfg_scale}, "
          f"remasking={args.remasking}, alpha={args.alpha}, alpha_min={args.alpha_min}, alpha_max={args.alpha_max}")

    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    assert tokenizer.pad_token_id != 126336

    prompts = ["Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?",
             "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages?",
             "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm?"]

    messages = [{"role": "user", "content": prompt} for prompt in prompts]
    prompts = [tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False) for message in messages]

    encoded_outputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    input_ids = encoded_outputs['input_ids'].to(args.device)
    attention_mask = encoded_outputs['attention_mask'].to(args.device)

    # 测试不同的调度策略
    schedules = ['fixed', 'linear', 'cosine', 'exponential']

    for schedule in schedules:
        print(f"\n{'='*60}")
        print(f"Testing schedule: {schedule}")
        print(f"{'='*60}")

        out = generate(
            model, input_ids, attention_mask,
            steps=args.steps, gen_length=args.gen_length, block_length=args.block_length,
            temperature=args.temperature, cfg_scale=args.cfg_scale,
            remasking=args.remasking,
            alpha_schedule=schedule,
            alpha=args.alpha, alpha_min=args.alpha_min, alpha_max=args.alpha_max
        )

        output = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)
        for idx, o in enumerate(output):
            print(f"\nPrompt {idx+1}:")
            print(o)
            print('-' * 50)

if __name__ == '__main__':
    main()
