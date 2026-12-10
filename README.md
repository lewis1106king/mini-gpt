# mini·gpt

1920–30년대 한국 소설로 직접 학습시킨 작은 GPT가, 브라우저 안에서 한 글자씩 글을 쓰고, 그 안에서 무슨 일이 일어나는지 보여 준다.

[English summary](#english-summary)

![mini·gpt 배너](docs/assets/banner.png)

![생성, 확률 막대, 어텐션이 함께 움직이는 데모](docs/assets/demo.gif)

[![데모](https://img.shields.io/badge/demo-live-4F5BD5)](https://lewis1106king.github.io/mini-gpt/)
[![license](https://img.shields.io/badge/code-MIT-171717)](LICENSE)
[![data](https://img.shields.io/badge/corpus-CC%20BY--SA%204.0-6B6B6B)](DATA_LICENSE.md)

**바로 써 보기:** https://lewis1106king.github.io/mini-gpt/

![첫 화면](docs/assets/hero.png)

서버도 API 키도 없다. 학습은 PyTorch로 하고, 가중치는 ONNX로 바꿔 브라우저의 ONNX Runtime Web(WASM, 단일 스레드)이 돌린다. 모델 클래스는 Hugging Face `transformers`를 쓰지 않고 GPT-2 스타일 디코더를 직접 썼다.

## 결과

이 저장소에 들어 있는 가중치는 **같은 구조의 짧은 CPU 학습**이다. 배치 64·5,000스텝의 본 학습은 [Colab 노트북](training/notebooks/train_colab.ipynb)으로 돌리고, 나온 파일로 `web/public/models/`를 바꾸면 된다.

| 모델 | 파라미터 | 토크나이저 | 코퍼스 | 학습 | 최저 검증 손실 | 브라우저 | 파일 |
|---|---|---|---|---|---|---|---|
| Small-char | 6,644,736 | 글자, 어휘 2,000 | 소설 270편, 약 446만 자 | CPU 4스레드, 배치 8, 3,000스텝, 19분 36초 | **3.019** | 약 6–7자/초 | fp16 14.6MB |

균등 분포의 손실은 ln(2000) ≈ 7.60이다. 검증 손실은 거기서 3.02까지 내려왔고, 학습 손실과는 0.2 안팎만 벌어져 있다. 맞춤법과 띄어쓰기가 문장 전체를 받치는 수준은 아니고, 조사·어미·자주 나오는 명사가 붙는 단계다. 손실 곡선은 아래와 같다.

![학습 손실과 검증 손실](docs/assets/loss.png)

fp32 ONNX와 PyTorch 로짓의 최대 절대 오차는 4.3e-6이다. fp16으로 바꾼 뒤 로짓 오차는 5.8e-3이다. 브라우저 첫 로딩은 모델 14.6MB와 WASM 런타임 약 15MB를 합쳐 30MB 근처다. 목표였던 25MB보다는 크다. 지금 ONNX Runtime Web은 단일 스레드로도 쓰는 15MB WASM 하나만 제공한다.

## 같은 프롬프트, 다른 스텝

프롬프트는 `나는 어릴 적에`. 온도 0.8, top-k 40, 시드 1337.

**0스텝.** 글자를 고르는 법이 없다.

> 나는 어릴 적에理寒통…렘○플쾌蘇支力쥬東聖ね뜸괴事렴義허可룰춧쉬끈…

**800스텝.** 한글과 조사가 붙기 시작한다.

> 나는 어릴 적에는 안에 안한 다지 아기저 일도 한 고, 동생각을 기는 이 동이나 무 대로 것이 생각하였지…

**3,000스텝.** 문장 끝과 접속이 보인다. 이야기는 아직 이어지지 않는다.

> 나는 어릴 적에는 거절을 한 체 전 사람은 같은 다 하고 자기의 기회를 이 이 시작하는 것이었다. 그것을 여자는 나를 바 아니요, 어떤 일어나 아니요, 그러나

사이트에서 온도를 낮추면 막대가 가장 높은 글자로 모이고, 글자를 누르면 그 시점의 확률과 어텐션으로 돌아간다.

## 구조

```mermaid
flowchart TD
  A[글자 하나 = 토큰 하나] --> B[토큰 임베딩 + 위치 임베딩]
  B --> C[디코더 블록 x 6]
  C --> D[LayerNorm → 인과 셀프 어텐션 → 잔차]
  C --> E[LayerNorm → MLP 4배, GELU → 잔차]
  D --> F[LayerNorm]
  E --> F
  F --> G[임베딩과 가중치를 공유한 로짓]
  G --> H[온도, top-k, 샘플]
```

| | |
|---|---|
| 층 / 헤드 / 차원 / 문맥 | 6 / 6 / 288 / 256 |
| 어텐션 | 학습은 SDPA, 내보내기는 `softmax(QKᵀ/√d + 마스크)` |
| 출력 | `logits`, `attn_0` … `attn_5` |
| 드롭아웃 | 이 체크포인트 0.1. 본 학습 설정은 0.2 |
| 옵티마이저 | AdamW, β 0.9 / 0.99, weight decay 0.1, 코사인 1e-3 → 1e-4 |
| 시드 | 1337 |

## 빠른 시작

```bash
# 학습 환경
cd training
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q

# 코퍼스. 원문 덤프는 받지 않고 후보 제목만 가져온다.
python -m data.download
python -m data.prepare

# 본 학습 (GPU). CPU 데모 일정은 configs/small_char_cpu.py
python -m minigpt.train --config configs/small_char.py
python -m minigpt.sample --ckpt runs/small_char/ckpt_best.pt --prompt "나는 어릴 적에"
python -m minigpt.export_onnx --ckpt runs/small_char/ckpt_best.pt

# 웹
cd ../web
npm ci
npm run dev    # http://localhost:5173/mini-gpt/
npm test
npm run test:e2e
```

Colab T4에서는 `training/notebooks/train_colab.ipynb`를 연다. 받은 `minigpt.onnx`, `vocab.json`, `meta.json`, `loss.json`, `samples.json`을 `web/public/models/`에 덮어쓰면 사이트가 그 체크포인트를 쓴다. 어휘 파일은 그 학습에서 만든 것과 짝이 맞아야 한다.

## 데이터와 라이선스

원문은 작가 사후 70년이 지나 퍼블릭 도메인이다. 위키문헌의 교정과 편집은 **CC BY-SA 4.0**이다. 작품별 URL은 [`training/data/sources.csv`](training/data/sources.csv)에 있다.

| 작가 | 사망 | 편수 |
|---|---|---|
| 김동인 | 1951 | 139 |
| 나도향 | 1926 | 28 |
| 현진건 | 1943 | 21 |
| 이광수 | 1950 | 7 |
| 이효석 | 1942 | 28 |
| 최서해 | 1932 | 16 |
| 김유정 | 1937 | 20 |
| 채만식 | 1950 | 3 |
| 강경애 | 1944 | 2 |
| 이해조 | 1927 | 5 |
| 이인직 | 1916 | 1 |

정제 뒤 학습 243편, 검증 27편. 같은 작품이 양쪽에 들어가지 않는다. 사망 연도는 널리 알려진 전기 연도이고, 목록은 `sources.csv`로 다시 확인할 수 있다. 자세한 조건은 [DATA_LICENSE.md](DATA_LICENSE.md).

코드는 [MIT](LICENSE)다. 코드 라이선스가 코퍼스까지 덮지는 않는다.

## 저장소

```
training/     모델, 토크나이저, 학습, ONNX, 코퍼스 스크립트
web/          Vite + React + TypeScript + Tailwind v4
docs/         설계, 디자인 메모, 스크린샷, GIF
```

테스트는 인과성(미래 토큰을 바꿔도 앞 로짓이 그대로), 어텐션 행 합 = 1, 미래 칸 = 0, SDPA와 수동 어텐션의 일치, 한 배치 과적합, PyTorch와 ONNX의 로짓 일치, 브라우저에서 글자가 늘어나는지까지 본다.

## 배운 것

- 어텐션 가중치가 필요하면 SDPA만으로는 부족하다. 학습 경로와 시각화 경로를 나누고, 둘의 출력이 같은지 테스트로 고정했다.
- 글자 단위는 시퀀스가 길지만, 토큰 하나가 화면에 보이는 글자라서 확률과 히트맵을 그대로 읽을 수 있다.
- 검증 작품을 섞지 않아야 손실이 정직하다. 곡선을 파일로 남기지 않으면 나중에 숫자를 지어 쓰게 된다.
- GitHub Pages는 멀티스레드 WASM용 격리 헤더를 붙이지 못한다. 추론은 단일 스레드로 두고, 매 글자마다 문맥을 다시 계산한다.
- 출처는 모델 파일과 같이 적는다. 원문과 위키 편집분의 라이선스는 다르다.

## 참고

가져와서 쓴 것과, 일부러 가져오지 않은 것을 구분해 두었다. 링크와 메모는 [docs/REFERENCES.md](docs/REFERENCES.md), 설계는 [docs/SPEC.md](docs/SPEC.md), 화면 토큰은 [docs/DESIGN.md](docs/DESIGN.md).

| 출처 | 가져온 것 |
|---|---|
| [nanoGPT](https://github.com/karpathy/nanoGPT) | 블록 구조, 설정 파일, 검증이 좋아질 때만 저장, 가중치 공유 |
| [minGPT](https://github.com/karpathy/minGPT) | 수식과 코드를 한 줄로 맞추는 주석 |
| [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | 사이트 설명 순서. 글자 → 어텐션 → 블록 → 샘플링 |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | 브라우저 ONNX, 온도·top-k, 한 번에 헤드 하나 |
| [Distill — interactive articles](https://distill.pub/2020/communicating-with-interactive-articles/) | 글자를 누르면 확률·히트맵·토큰 정보가 같이 이동 |
| [TensorFlow Playground](https://playground.tensorflow.org/) | 열자마자 생성. 슬라이더는 다시 추론하지 않음 |
| [Geist](https://vercel.com/geist/introduction), [Linear](https://linear.app/), [Apple HIG](https://developer.apple.com/design/human-interface-guidelines/motion) | 역할 색, 1px 테두리, 120–280ms 모션 |
| [Pretendard](https://github.com/orioncactus/pretendard) | UI와 본문. SIL OFL |

글꼴 라이선스 원문은 `web/src/assets/fonts/`에 있다. Pretendard Variable, JetBrains Mono 모두 OFL이다.

## 배포

`main`에 푸시되면 `.github/workflows/pages.yml`이 `web/`을 빌드해 GitHub Pages로 올린다. 저장소 설정에서 Pages의 소스를 **GitHub Actions**로 한 번 켜야 한다. 주소는 `https://<사용자>.github.io/mini-gpt/`이고, Vite `base`는 `/mini-gpt/`이다.

## English summary

mini-gpt is a character-level GPT-2-style decoder (6 layers, 6 heads, 288 dimensions, context 256, 6.64M parameters) trained from scratch on 270 public-domain Korean novels from Korean Wikisource. The original texts are in the public domain; Wikisource’s editorial layer is CC BY-SA 4.0. The browser demo runs a 14.6MB fp16 ONNX model with ONNX Runtime Web, single-thread WASM, and shows next-character probabilities and per-layer attention while the text is generated.

The checkpoint in this repo is a 3,000-step CPU run (batch 8, 19.6 minutes). Best validation loss is 3.019, down from a uniform baseline of about 7.60. A Colab notebook trains the full 5,000-step schedule. Code is MIT. There is no server and no API key.

Live demo: https://lewis1106king.github.io/mini-gpt/
