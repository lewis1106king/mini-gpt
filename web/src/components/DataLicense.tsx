import { useEffect, useState } from "react";
import type { SourcesFile } from "../types";

const nf = new Intl.NumberFormat("ko-KR");

export function DataLicense() {
  const [data, setData] = useState<SourcesFile | null>(null);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data/sources.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then(setData)
      .catch(() => setData(null));
  }, []);

  const byAuthor = new Map<string, { death: number; chars: number; works: number }>();
  for (const work of data?.works ?? []) {
    const prev = byAuthor.get(work.author) ?? { death: work.death, chars: 0, works: 0 };
    prev.chars += work.chars;
    prev.works += 1;
    byAuthor.set(work.author, prev);
  }
  const authors = [...byAuthor.entries()].sort((a, b) => b[1].chars - a[1].chars);
  const total = authors.reduce((sum, [, row]) => sum + row.chars, 0);

  return (
    <section className="section alt" id="data">
      <div className="page">
        <div className="section-head">
          <h2 className="h-l">데이터와 라이선스</h2>
          <p className="body muted">
            한국어 위키문헌의 퍼블릭 도메인 소설이다. 원문은 작가 사후 70년이 지난 저작이고, 위키문헌의 교정과 편집은 CC BY-SA 4.0이다.
          </p>
        </div>
        <p className="mono" style={{ marginTop: 0 }}>
          작품 {nf.format(data?.works.length ?? 0)}편 · {nf.format(total)}자 · 작가 {authors.length}명
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>작가</th>
                <th>사망</th>
                <th>편수</th>
                <th>글자 수</th>
              </tr>
            </thead>
            <tbody>
              {authors.map(([name, row]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td className="mono">{row.death}</td>
                  <td className="mono">{row.works}</td>
                  <td className="mono">{nf.format(row.chars)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <details style={{ marginTop: 16 }}>
          <summary className="label">작품 목록과 출처</summary>
          <div className="table-wrap" style={{ marginTop: 12 }}>
            <table>
              <thead>
                <tr>
                  <th>제목</th>
                  <th>작가</th>
                  <th>글자</th>
                  <th>분할</th>
                </tr>
              </thead>
              <tbody>
                {(data?.works ?? []).map((work) => (
                  <tr key={work.url}>
                    <td>
                      <a href={work.url}>{work.title}</a>
                    </td>
                    <td>{work.author}</td>
                    <td className="mono">{nf.format(work.chars)}</td>
                    <td>{work.split === "train" ? "학습" : "검증"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
        <p className="caption" style={{ marginTop: 16 }}>
          템플릿은 PD-old-70. 사망 연도는 널리 알려진 전기 연도이며, 목록은 training/data/sources.csv에 남겨 두었다. 같은 작품이 학습과 검증에 동시에 들어가지 않는다.
        </p>
      </div>
    </section>
  );
}
