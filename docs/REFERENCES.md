# REFERENCES — 미니 GPT 직접 만들기

> 조사일: 2026-12-10 (KST). 설계·코드·시각화 레퍼런스를 "무엇을 가져올지" 중심으로 정리했습니다.
> 수치는 출처에 적힌 값이거나, 이 폴더의 `research/`에서 직접 측정한 값입니다(측정한 것은 "직접 측정"으로 표시).

---

## 1. 모델·학습 코드 레퍼런스

### 1.1 Karpathy — nanoGPT
- 링크: https://github.com/karpathy/nanoGPT
- 사실: 2025-11 README에 "old and deprecated, nanochat을 보라"는 안내가 추가됨. 그래도 GPT 구조를 가장 단순하게 보여 주는 교육용 코드로 여전히 표준 참고 자료.
- 셰익스피어 글자 단위 설정(`config/train_shakespeare_char.py`): 6 layers / 6 heads / 384 dim, block 256, batch 64, dropout 0.2, lr 1e-3 → 1e-4 cosine, 5,000 iters, weight tying. 약 10.7M 파라미터.
- **가져올 것**
  - 모델 한 파일(`model.py`)에 GPT 전체를 읽기 쉽게 담는 구조. 블록 = LayerNorm → Causal Self-Attention → 잔차, LayerNorm → MLP(4×) → 잔차.
  - 설정은 코드가 아니라 `configs/*.py`로 분리(실험 재현).
  - 검증 손실이 좋아질 때만 체크포인트 저장(작은 데이터는 과적합하므로).
  - 토큰 임베딩과 출력층 가중치 공유(weight tying)로 파라미터 절약.

### 1.2 Karpathy — "Let's build GPT: from scratch, in code, spelled out" (영상)
- 링크: https://www.youtube.com/watch?v=kCc8FmEb1nY
- **가져올 것**: 설명 순서 그대로 웹 데모의 "어떻게 만들었나" 섹션 순서로 사용 — 빅램 → 셀프 어텐션(한 헤드) → 멀티헤드 → 블록 쌓기 → 학습. README와 사이트 모두 이 순서로 "작은 것에서 큰 것으로" 설명.

### 1.3 Karpathy — minGPT
- 링크: https://github.com/karpathy/minGPT
- 특징: "small, clean, interpretable and educational"을 목표로 한 재구현.
- **가져올 것**: 코드 주석 스타일 — 수식과 코드 줄을 1:1로 대응시키는 짧은 주석. 함수 하나에 한 가지 일.

### 1.4 Karpathy — llm.c
- 링크: https://github.com/karpathy/llm.c
- 특징: C/CUDA로 GPT-2 학습, PyTorch 참조 구현(`train_gpt2.py`)을 나란히 둠.
- **가져올 것**: "참조 구현과 결과를 비교해 검증한다"는 태도. 우리 프로젝트에서는 **PyTorch 출력 vs ONNX Runtime(파이썬) vs 브라우저 ONNX Runtime Web 출력의 로짓 일치 테스트**로 같은 방식을 적용.

---

## 2. 인터랙티브 ML 설명(Explainer) 레퍼런스

### 2.1 Transformer Explainer (Georgia Tech Polo Club)
- 데모: https://poloclub.github.io/transformer-explainer/
- 코드: https://github.com/poloclub/transformer-explainer
- 논문: https://arxiv.org/html/2408.04619
- 사실: nanoGPT 기반 GPT-2를 PyTorch → ONNX로 변환해 **브라우저에서 ONNX Runtime Web으로 실행**. Svelte + D3.
- **가져올 것**
  - 브라우저에서 실시간 모델 실행 + 사용자가 직접 문장 입력 + 샘플링 파라미터(temperature, top-k) 조절.
  - **개요(Overview) → 확대해서 단계별 설명(Expanded View)** 의 2단계 구조. 처음부터 모든 걸 보여 주지 않고, 클릭하면 부드럽게 확대.
  - 색 의미 규칙: 토큰 임베딩은 회색(변환 전), Q는 파랑, K는 빨강, 어텐션 점수는 보라(둘의 결합). 색이 역할과 계산을 설명하게 함.
  - 한 번에 **블록 하나, 헤드 하나**만 보여 주어 정보 과부하 방지. 나머지는 흐려지는 흐름으로 "더 있다"는 것만 암시.
  - 블록 전환 시 "접히고 펼쳐지는" 애니메이션으로 방향 감각 유지.
  - 벡터는 실제 차원에 비례한 세로 막대로 표현, 호버하면 값 히트맵.

### 2.2 Brendan Bycroft — LLM Visualization
- 링크: https://bbycroft.net/llm · 코드: https://github.com/bbycroft/llm-viz
- 특징: GPT 구조 전체를 3D로 보여 주고, 덧셈·곱셈 단위까지 단계별 워크스루.
- **가져올 것**: 단계별 워크스루(이전/다음 버튼으로 한 단계씩) 패턴. 3D는 모바일·성능 부담이 커서 **우리 프로젝트에서는 쓰지 않고**, 2D 단계 스텝퍼로 대체.

### 2.3 Distill.pub — "Communicating with Interactive Articles" (2020)
- 링크: https://distill.pub/2020/communicating-with-interactive-articles/
- 정리된 디자인 패턴: **Explorable explanations**(독자가 변수를 바꾸면 결과를 봄), **Guided exploration**(혼란을 막는 제약이 있는 인터랙션), **Linked views**(여러 뷰가 같은 선택을 공유해 함께 바뀜), 분할·애니메이션으로 조금씩 전달.
- **가져올 것**
  - Linked views: 생성된 글자 하나를 클릭하면 → 그 시점의 확률 막대, 어텐션 히트맵, 토큰 표가 **동시에** 그 시점으로 이동.
  - Guided exploration: 슬라이더 범위를 의미 있는 구간으로 제한(예: temperature 0.1–1.5), 기본값은 가장 보기 좋은 값.
  - 예시로 든 "A Visual Introduction to Machine Learning"(http://www.r2d3.us/visual-intro-to-machine-learning-part-1/): 하나의 그림을 계속 변형시키며 설명하는 방식.

### 2.4 TensorFlow Playground
- 링크: https://playground.tensorflow.org/
- 논문(설계 원칙): "Visualizing for the Non-Expert" 계열, Smilkov et al., "Direct-Manipulation Visualization of Deep Networks" https://arxiv.org/abs/1708.03788
- **가져올 것**
  - 설치·로그인 없이 열자마자 학습/추론이 돌아가는 "즉시 시작".
  - 모든 조작이 **직접 조작(direct manipulation)**: 슬라이더를 움직이면 결과가 바로 바뀜. 제출 버튼 없음.
  - 호버하면 해당 부분의 출력값을 크게 보여 주는 디테일.

### 2.5 기타 참고 (attention 출력 포함 ONNX)
- https://huggingface.co/iaintheardofu/distilgpt2-attn-onnx — 기본 ONNX 내보내기는 attention 텐서를 내보내지 않으므로, 시각화용으로 attention 확률을 이름 붙인 출력(`attn_0` … )으로 따로 내보낸 사례.
- **가져올 것**: 우리도 모델 `forward`에 `return_attn` 옵션을 두고, attention 가중치를 명시적 출력으로 ONNX에 포함.

---

## 3. 프로 디자인 시스템

### 3.1 Vercel Geist
- 링크: https://vercel.com/geist/introduction · 색: https://vercel.com/geist/colors · 타이포: https://vercel.com/geist/typography
- **가져올 것**
  - 회색 10단계 스케일: 1–3 컴포넌트 배경(기본/호버/눌림), 4–6 테두리(기본/호버/눌림), 9–10 텍스트·아이콘. 색은 **역할로** 이름 붙임.
  - 배경은 2개만(Background 1 기본, Background 2 은은한 구분).
  - "테두리는 한 번만 그려라" — 겹친 반투명 테두리가 교차점에서 진해지는 것 방지. 그림자는 반투명으로.
  - 타이포는 Heading / Label / Copy / Mono로 용도별 스타일 세트(크기+행간+자간+굵기 묶음). 숫자는 tabular figures.
  - 디스플레이 제목은 음수 자간(클수록 더 좁게), 굵기는 400/500/600만(700 이상 없음) → 차분한 인상.
  - Mono는 코드와 작은 섹션 라벨(eyebrow)에만.

### 3.2 Linear
- 참고 정리: https://stylepack.ai/library/linear · https://tastekit.dev/apps/linear/app/DESIGN.md
- 특징: 거의 검정에 가까운 바탕(#08090A)과 살짝 떠 있는 패널(#141516). 색 변화보다 **흰색 투명도 단계**로 정보 위계를 만듦. 모션은 짧고 최소(약 0.1s, ease-out 계열).
- **가져올 것**: 다크 모드를 "어두운 테마를 덧씌운 것"이 아니라 기본 매체로 설계. 패널 구분은 그림자보다 1px 테두리 + 배경 1단계 차이. UI 전환은 100–160ms.

### 3.3 Apple Human Interface Guidelines — Motion / Dark Mode
- 링크: https://developer.apple.com/design/human-interface-guidelines/motion · https://developer.apple.com/design/human-interface-guidelines/dark-mode
- **가져올 것**
  - 모션은 상태·피드백·안내를 전달할 때만. 자주 반복하는 조작에는 애니메이션을 넣지 않거나 아주 짧게.
  - `prefers-reduced-motion`이면 이동·확대·블러 대신 즉시 전환 또는 투명도 변화만. 단, 피드백 자체는 남김.
  - 라이트/다크를 각각 따로 조정(다크는 라이트를 단순히 반전하지 않음).

### 3.4 한국어 타이포그래피 — Pretendard
- 링크: https://github.com/orioncactus/pretendard (SIL OFL 1.1)
- 특징: Inter + 본고딕(Source Han Sans) 기반, 가변 글꼴, **가변 다이나믹 서브셋**으로 용량 절감.
- 한국어 조판 규칙 참고: https://www.public-id.co.kr/design-docs/foundations/typography.html
- **가져올 것**
  - UI와 생성 텍스트 모두 Pretendard Variable(다이나믹 서브셋).
  - 한글 본문 `word-break: keep-all`(단어 중간에서 줄바꿈 방지), 양쪽 정렬 금지, 본문 행간 1.6 안팎.
  - 숫자·토큰 ID·손실값은 Mono + tabular figures로 흔들림 없이.

---

## 4. 코퍼스(학습 데이터) 라이선스 조사

### 4.1 법령·정책
- 저작권법 제39조: 저작재산권은 저작자 사망 후 70년(사망 다음 해 1월 1일부터 기산). https://www.law.go.kr/lsLinkProc.do?joNo=003900&lsClsCd=L&lsNm=%EC%A0%80%EC%9E%91%EA%B6%8C%EB%B2%95&mode=11
- 한국어 위키문헌 저작권 정책: 문서 자체는 CC BY-SA 4.0 / GFDL. https://ko.wikisource.org/wiki/위키문헌:저작권_정책
- 위키문헌 퍼블릭 도메인 안내: https://ko.wikisource.org/wiki/위키문헌:퍼블릭_도메인

### 4.2 출처 후보
| 출처 | 라이선스 | 판단 |
|---|---|---|
| 한국어 위키문헌 덤프 https://dumps.wikimedia.org/kowikisource/latest/ | 원문 PD(작가 사후 70년) + 위키 편집분 CC BY-SA 4.0 | **채택**. 덤프 149.6MB(bz2), 2026-12-01판. 작가별 `{{PD-old-70}}` 템플릿으로 필터 가능 |
| kowikitext(한국어 위키백과) https://github.com/lovit/kowikitext | CC BY-SA 3.0 | 가능하지만 백과사전 문체라 생성 결과가 딱딱함. 2순위 |
| Project Gutenberg 한국어 https://www.gutenberg.org/browse/languages/ko | PD | 한국어 원문 문학이 거의 없음(사전 등) → 제외 |
| 공유마당 https://gongu.copyright.or.kr | 작품마다 다름(CC-BY-ND, NC 등 섞임) | 작품별 확인 필요 → 보조 |
| KoAlpaca | CC-BY-NC-4.0 | 비상업 조건, 다른 모델 생성물 → 제외 |

### 4.3 직접 측정 (research/ 폴더, 2026-12-01 한국어 위키문헌 덤프)
- 작가 본인이 쓴 한국어 작품이고, 작가 페이지가 `PD-old-70`(사후 70년 경과)이며, 한글 비율 50% 이상인 문서: **557편, 약 585만 자**.
- 그중 소설(산문) 작가 11명(김동인, 나도향, 현진건, 이광수, 이효석, 최서해, 김유정, 채만식, 강경애, 이해조, 이인직): **270편, 약 451만 자**.
- 글자 종류: 전체 4,889종, 그중 한글 음절 1,932종. 빈도 상위 500종이 95.6%, 상위 1,000종이 98.9%, 상위 1,500종이 99.5%, 상위 2,000종이 99.75%를 덮음. 5회 미만 등장 글자 1,970종.
- 제외한 작가: 사망 연도가 늦거나 불분명한 작가(예: 백석 1995, 염상섭 1963, 계용묵 1961, 주요한 1979, 이태준 — 사망 연도 불명으로 처리)와 번역 작품.

---

## 5. 브라우저 추론·배포

- ONNX Runtime Web — WebGPU EP: https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html
  - 가벼운 모델은 기본 WASM EP로 충분하고 바이너리가 작음. → 우리 5M 모델은 **WASM EP 기본**, WebGPU는 선택.
- ONNX Runtime Web 배포(필요한 .wasm/.mjs 파일): https://onnxruntime.ai/docs/tutorials/web/deploy.html
- 큰 모델 external data: https://onnxruntime.ai/docs/tutorials/web/large-models.html (우리 모델은 수십 MB 이하라 해당 없음, 단일 .onnx로 충분)
- PyTorch ONNX 내보내기: https://docs.pytorch.org/docs/main/onnx.html (`torch.onnx.export`, `dynamic_axes`로 시퀀스 길이 가변)
- GitHub Pages 제한: https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits — 게시 사이트 1GB, 월 100GB 대역폭(소프트), 시간당 10빌드(소프트, 커스텀 Actions 배포는 제외).
- GitHub 큰 파일: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github — 50MiB 초과 시 경고, 100MiB 초과는 차단. → 모델 파일은 50MB 아래로 유지.
