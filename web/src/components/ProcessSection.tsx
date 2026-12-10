export function ProcessSection() {
  return (
    <section className="section" id="process">
      <div className="page">
        <div className="section-head">
          <h2 className="h-l">만든 과정</h2>
          <p className="body muted">라이브러리의 GPT 클래스를 부르지 않고, 수식과 같은 순서로 코드를 썼다.</p>
        </div>
        <div className="stack">
          <article className="panel" style={{ padding: 24 }}>
            <h3 className="h-m">막혔던 것</h3>
            <p className="body muted">
              PyTorch의 scaled dot-product attention은 빠르지만 가중치를 돌려주지 않는다. 학습은 그 경로를 쓰고, 시각화와 ONNX는 softmax(QKᵀ/√d)를 직접 계산하는 경로를 쓴다. 두 경로의 출력이 같은지는 테스트로 고정했다.
            </p>
            <p className="body muted">
              글자 단위로 두면 시퀀스가 길어지지만, 토큰 하나가 화면에 보이는 글자 하나라서 확률 막대와 히트맵을 그대로 읽을 수 있다. 자모로 쪼개면 깨진 글자가 중간에 나온다.
            </p>
            <p className="body muted">
              GitHub Pages는 멀티스레드 WASM에 필요한 격리 헤더를 붙이지 못한다. 그래서 추론은 단일 스레드 WASM으로 고정했다. 매 글자마다 문맥 전체를 다시 계산하고, KV 캐시는 넣지 않았다.
            </p>
          </article>
          <article className="panel" style={{ padding: 24 }}>
            <h3 className="h-m">배운 것</h3>
            <p className="body muted">
              손실이 ln(어휘 크기)에서 내려가는 것을 봐야 모델이 배우는지 알 수 있다. 검증 작품을 학습 작품과 섞지 않아야 그 숫자가 정직하다. 체크포인트마다 같은 프롬프트로 글을 받아 두면, 손실 곡선만으로는 안 보이는 변화가 문장으로 남는다.
            </p>
            <p className="body muted">
              브라우저에 올리려면 가중치를 fp16으로 줄이고, 로짓은 fp32로 남겨 샘플링이 흔들리지 않게 하는 편이 낫다. 출처와 라이선스는 모델 파일과 같이 적어야 한다. 원문은 퍼블릭 도메인이고, 위키문헌 편집분은 CC BY-SA 4.0이다.
            </p>
          </article>
        </div>
      </div>
    </section>
  );
}
