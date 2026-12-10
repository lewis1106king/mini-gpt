# 기본 Small 글자 모델. SPEC 7.2 / 8.1.
# RTX 4060 또는 Colab T4에서 이 설정으로 학습한다.

name = "small_char"
train_path = "data/processed/train.txt"
val_path = "data/processed/val.txt"
out_dir = "runs/small_char"

n_layer = 6
n_head = 6
n_embd = 288
block_size = 256
vocab_size = 2000
min_count = 5
dropout = 0.2

batch_size = 64
max_iters = 5000
warmup_iters = 100
learning_rate = 1e-3
min_lr = 1e-4
beta1 = 0.9
beta2 = 0.99
weight_decay = 0.1
grad_clip = 1.0

eval_interval = 250
eval_batches = 20
log_interval = 10
patience = 6
sample_iters = [0, 250, 1000, 2500, 5000]
sample_tokens = 120
seed = 1337
