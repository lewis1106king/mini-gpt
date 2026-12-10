import { useState } from "react";

const STEPS = [
  {
    title: "글자를 숫자로",
    body: "한 토큰은 눈에 보이는 글자 하나다. 자주 나오는 글자 1,998개와 특수 토큰 둘, <unk>와 작품 끝 <|endoftext|>를 더해 어휘는 2,000이다. 다섯 번보다 적게 나온 글자는 <unk>가 된다.",
  },
  {
    title: "임베딩과 위치",
    body: "각 id는 288차원 벡터가 된다. 문맥 위치 0부터 255도 같은 크기의 벡터를 갖고, 둘을 더한다. 그래서 모델은 ‘무슨 글자인지’와 ‘어디에 있는지’를 함께 본다.",
  },
  {
    title: "인과 어텐션",
    body: "쿼리·키·값으로 나눈 뒤 점수를 √48로 나눈다. 미래 칸은 매우 작은 수로 막아 소프트맥스 뒤에 0이 된다. 각 행의 합은 1이다. 헤드는 6개이고, 한 번에 헤드 하나만 히트맵으로 본다.",
  },
  {
    title: "블록을 쌓기",
    body: "블록 하나는 LayerNorm, 어텐션, 잔차, 그리고 LayerNorm, 4배 MLP, GELU, 잔차다. 이 블록을 6층 쌓는다. 잔차가 있어서 층을 더해도 앞의 정보가 사라지지 않는다.",
  },
  {
    title: "확률과 샘플링",
    body: "마지막 LayerNorm을 지나 토큰 임베딩과 같은 가중치로 2,000개 로짓을 만든다. 온도로 나누고 top-k 밖은 버린 다음 하나를 뽑는다. 슬라이더는 이 마지막 단계만 바꾸므로 모델을 다시 돌리지 않는다.",
  },
];

export function ArchitectureStepper() {
  const [step, setStep] = useState(0);
  const [dim, setDim] = useState(false);

  const go = (next: number) => {
    setDim(true);
    window.setTimeout(() => {
      setStep(next);
      setDim(false);
    }, 140);
  };

  return (
    <section className="section" id="architecture">
      <div className="page">
        <div className="section-head">
          <h2 className="h-l">구조 설명</h2>
          <p className="body muted">글자에서 다음 글자 확률까지, 다섯 단계로 따라간다.</p>
        </div>
        <div className="steps">
          <div className="step-list" role="tablist" aria-label="구조 단계">
            {STEPS.map((item, index) => (
              <button key={item.title} type="button" role="tab" aria-current={index === step ? "step" : undefined} onClick={() => go(index)}>
                <span className="caption">0{index + 1}</span>
                <div className="label">{item.title}</div>
              </button>
            ))}
          </div>
          <div className={`panel step-panel${dim ? " is-dim" : ""}`}>
            <h3 className="h-m">{STEPS[step].title}</h3>
            <p className="body muted">{STEPS[step].body}</p>
            <div style={{ display: "flex", gap: 8, marginTop: 16 }}>
              <button type="button" className="btn" disabled={step === 0} onClick={() => go(step - 1)}>
                이전
              </button>
              <button type="button" className="btn primary" disabled={step === STEPS.length - 1} onClick={() => go(step + 1)}>
                다음
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
