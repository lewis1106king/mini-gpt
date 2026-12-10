# Small과 같은 구조(6층 / 6헤드 / 288 / 문맥 256).
# GPU가 없는 환경에서 데모 가중치를 만들기 위한 짧은 일정.
# 배치는 줄이고 반복도 줄였다. 본 학습은 configs/small_char.py (Colab T4).

name = "small_char_cpu"
train_path = "data/processed/train.txt"
val_path = "data/processed/val.txt"
out_dir = "runs/small_char_cpu"

n_layer = 6
n_head = 6
n_embd = 288
block_size = 256
vocab_size = 2000
min_count = 5
dropout = 0.1

batch_size = 8
max_iters = 3000
warmup_iters = 100
learning_rate = 1e-3
min_lr = 1e-4
beta1 = 0.9
beta2 = 0.99
weight_decay = 0.1
grad_clip = 1.0

eval_interval = 100
eval_batches = 8
log_interval = 20
patience = 0
sample_iters = [0, 200, 800, 1600, 3000]
sample_tokens = 80
seed = 1337
