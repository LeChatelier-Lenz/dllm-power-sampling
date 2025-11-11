# Set the environment variables first before running the command.
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export CUDA_VISIBLE_DEVICES=2  # 修改这里来指定GPU: 0,1,2,3,4,5

task=gsm8k
length=256
steps=128
block_length=32
num_fewshot=5
remasking=low_confidence_power
factor=1.0
batch_size=1
model_path='/home/zhounan/models/models--GSAI-ML--LLaDA-8B-Instruct'
save_dir="./results/${task}"

ACCEL_CONFIG="accelerate_config.yaml"


# # Scenario 1: baseline (low_confidence)
# echo "Running Scenario 1: baseline (low_confidence)..."
# accelerate launch --config_file ${ACCEL_CONFIG} eval.py --tasks ${task} --num_fewshot ${num_fewshot} \
# --confirm_run_unsafe_code --model llada_dist --batch_size ${batch_size} \
# --model_args model_path=${model_path},gen_length=${length},steps=${steps},block_length=${block_length},remasking=low_confidence,show_speed=True,save_dir=${save_dir}/baseline_gen_length${length}_steps${steps}

# # Scenario 2: power sampling (low_confidence_power)
# echo "Running Scenario 2: power sampling (low_confidence_power)..."
# accelerate launch --config_file ${ACCEL_CONFIG} eval.py --tasks ${task} --num_fewshot ${num_fewshot} \
# --confirm_run_unsafe_code --model llada_dist --batch_size ${batch_size} \
# --model_args model_path=${model_path},gen_length=${length},steps=${steps},block_length=${block_length},remasking=low_confidence_power,show_speed=True,save_dir=${save_dir}/power_gen_length${length}_steps${steps}


# Scenario 3: block MCMC refinement (low_confidence with MCMC)
echo "Running Scenario 3: block MCMC refinement..."
accelerate launch --config_file ${ACCEL_CONFIG} eval.py --tasks ${task} --num_fewshot ${num_fewshot} \
--confirm_run_unsafe_code --model llada_dist --batch_size ${batch_size} \
--model_args model_path=${model_path},gen_length=${length},steps=${steps},block_length=${block_length},remasking=low_confidence_power,enable_block_mcmc=True,n_mcmc_steps=3,mcmc_alpha=4.0,mcmc_temperature=0.8,show_speed=True,save_dir=${save_dir}/block_mcmc_gen_length${length}_steps${steps}
