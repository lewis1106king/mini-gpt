# Small과 같은 구조(6층 / 6헤드 / 288 / 문맥 256).
# 이 머신의 AVX-512 BF16, 스레드 전부, 배치 8이 토큰 처리량이 가장 좋았다.
# 3만 스텝은 약 2.5–3시간. 검증 손실이 가장 낮은 가중치만 남긴다.

name = "small_char_cpu"
train_path = "data/processed/train.txt"
val_path = "data/processed/val.txt"
out_dir = "runs/small_char_long"

n_layer = 6
n_head = 6
n_embd = 288
block_size = 256
vocab_size = 2000
min_count = 5
dropout = 0.1
bf16 = True

batch_size = 8
max_iters = 34000
warmup_iters = 300
learning_rate = 1e-3
min_lr = 1e-4
beta1 = 0.9
beta2 = 0.99
weight_decay = 0.1
grad_clip = 1.0

eval_interval = 500
eval_batches = 12
log_interval = 100
patience = 0
sample_iters = [0, 2000, 8000, 16000, 26000, 34000]
sample_tokens = 120
seed = 1337
