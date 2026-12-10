# 테스트·저사양 확인용. 배포 기본 모델이 아니다.

name = "tiny_char"
train_path = "data/processed/train.txt"
val_path = "data/processed/val.txt"
out_dir = "runs/tiny_char"

n_layer = 2
n_head = 2
n_embd = 64
block_size = 64
vocab_size = 2000
min_count = 5
dropout = 0.1

batch_size = 8
max_iters = 40
warmup_iters = 5
learning_rate = 1e-3
min_lr = 1e-4
beta1 = 0.9
beta2 = 0.99
weight_decay = 0.1
grad_clip = 1.0

eval_interval = 20
eval_batches = 2
log_interval = 10
patience = 0
sample_iters = [0, 40]
sample_tokens = 40
seed = 1337
