import { useEffect, useState } from "react";
import { LossChart } from "./LossChart";
import { useDemo } from "../state/store";
import type { LossFile, SampleFile } from "../types";

const nf = new Intl.NumberFormat("ko-KR");

export function TrainingSection() {
  const meta = useDemo((s) => s.meta);
  const [loss, setLoss] = useState<LossFile | null>(null);
  const [samples, setSamples] = useState<SampleFile>([]);
  const [which, setWhich] = useState(0);

  useEffect(() => {
    const base = import.meta.env.BASE_URL;
    fetch(`${base}models/loss.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then(setLoss)
      .catch(() => setLoss(null));
    fetch(`${base}models/samples.json`)
      .then((res) => (res.ok ? res.json() : []))
      .then((rows: SampleFile) => {
        setSamples(rows);
        setWhich(Math.max(0, rows.length - 1));
      })
      .catch(() => setSamples([]));
  }, []);

  const point = samples[which];
  const sample = point?.samples.find((row) => row.prompt.startsWith("나는")) ?? point?.samples[0];
  const best = meta?.best_val_loss;

  return (
    <section className="section alt" id="record">
      <div className="page">
        <div className="section-head">
          <h2 className="h-l">학습 기록</h2>
          <p className="body muted">
            같은 프롬프트로 받은 글을 스텝마다 남겨, 모델이 글자를 배워 가는 과정을 본다.
            {meta?.schedule === "cpu-short"
              ? " 이 체크포인트는 CPU에서 짧게 학습한 데모다. 같은 구조로 5,000스텝을 돌리려면 Colab 노트북을 쓴다."
              : ""}
          </p>
        </div>
        {meta ? (
          <div className="table-wrap" style={{ marginBottom: 24 }}>
            <table>
              <tbody>
                <tr>
                  <th>파라미터</th>
                  <td className="mono">{nf.format(meta.n_params)}</td>
                  <th>구조</th>
                  <td className="mono">
                    {meta.n_layer}층 · {meta.n_head}헤드 · {meta.n_embd}차원 · 문맥 {meta.block_size}
                  </td>
                </tr>
                <tr>
                  <th>검증 손실</th>
                  <td className="mono">{best == null ? "—" : best.toFixed(3)}</td>
                  <th>학습</th>
                  <td className="mono">
                    {meta.train.max_iters}스텝 · 배치 {meta.train.batch_size} · 드롭아웃 {meta.train.dropout}
                  </td>
                </tr>
                <tr>
                  <th>장치</th>
                  <td className="mono">{meta.device}</td>
                  <th>파일</th>
                  <td className="mono">
                    {(meta.onnx_bytes / 1e6).toFixed(1)} MB · {meta.dtype}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        ) : null}
        <div className="panel" style={{ padding: 16, marginBottom: 24 }}>
          <div style={{ display: "flex", gap: 16, marginBottom: 8 }} className="caption">
            <span style={{ color: "var(--text-3)" }}>학습 손실</span>
            <span style={{ color: "var(--accent)" }}>검증 손실</span>
          </div>
          <LossChart loss={loss} />
          {loss ? (
            <table className="sr-only">
              <caption>검증 손실</caption>
              <tbody>
                {loss.val.map((row) => (
                  <tr key={row.iter}>
                    <td>{row.iter}</td>
                    <td>{row.loss.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
        <div className="samples">
          <div className="seg" role="group" aria-label="체크포인트">
            {samples.map((row, index) => (
              <button key={row.iter} type="button" className="label" aria-pressed={index === which} onClick={() => setWhich(index)}>
                {row.iter === 0 ? "시작" : `${nf.format(row.iter)}`}
              </button>
            ))}
          </div>
          {sample ? (
            <article className="panel sample-text generated">
              <div className="caption" style={{ marginBottom: 8 }}>
                프롬프트 · {sample.prompt}
              </div>
              {sample.text}
            </article>
          ) : (
            <p className="caption">체크포인트 샘플이 없다.</p>
          )}
        </div>
      </div>
    </section>
  );
}
