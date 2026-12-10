import { AttentionHeatmap } from "./components/AttentionHeatmap";
import { ArchitectureStepper } from "./components/ArchitectureStepper";
import { Controls } from "./components/Controls";
import { DataLicense } from "./components/DataLicense";
import { GeneratedText } from "./components/GeneratedText";
import { MobileSheet } from "./components/MobileSheet";
import { ProbBars } from "./components/ProbBars";
import { ProcessSection } from "./components/ProcessSection";
import { PromptInput } from "./components/PromptInput";
import { StepScrubber } from "./components/StepScrubber";
import { TokenInfo } from "./components/TokenInfo";
import { TopBar } from "./components/TopBar";
import { TrainingSection } from "./components/TrainingSection";
import { useGeneration } from "./hooks/useGeneration";

export function App() {
  useGeneration();
  return (
    <>
      <a className="skip" href="#demo">
        데모로 건너뛰기
      </a>
      <TopBar />
      <main>
        <section className="hero" id="demo">
          <div className="page">
            <h1 className="display">글자를 짓는 작은 모델</h1>
            <p className="body">
              1920–30년대 한국 소설로 직접 학습시킨 GPT가, 브라우저 안에서 한 글자씩 글을 쓴다. 글자를 누르면 그때의 확률과 어텐션으로 돌아간다.
            </p>
          </div>
        </section>
        <div className="page">
          <div className="demo-grid">
            <div className="demo-main stack">
              <PromptInput />
              <GeneratedText />
              <StepScrubber />
              <Controls />
            </div>
            <MobileSheet>
              <ProbBars />
              <AttentionHeatmap />
              <TokenInfo />
            </MobileSheet>
          </div>
        </div>
        <TrainingSection />
        <ArchitectureStepper />
        <DataLicense />
        <ProcessSection />
      </main>
      <footer className="footer">
        <div className="page caption">
          김정우 · 코드 MIT · 위키문헌 편집분 CC BY-SA 4.0 ·{" "}
          <a href="https://ko.wikisource.org/wiki/위키문헌:저작권_정책">위키문헌 저작권 정책</a>
        </div>
      </footer>
    </>
  );
}
