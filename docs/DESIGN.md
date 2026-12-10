# 디자인 메모

조용한 실험 도구. 기준은 Vercel Geist, Linear, Apple HIG의 모션이다.

## 토큰

색·글자·간격·모서리는 `web/src/styles/tokens.css`와 `global.css`만 쓴다.

- 간격은 4px 그리드. 모서리는 8px(컨트롤), 12px(패널), 999px(막대·칩)만.
- 굵기는 400 / 500 / 600.
- 테마 기본값은 라이트. 토글은 `localStorage` 키 `mini-gpt-theme`.
- 본문 `--text-3`는 스펙의 `#8A8A8A`가 흰 배경에서 대비 4.5:1에 못 미쳐 `#6B6B6B`로 올렸다. 다크는 `#A4A8B0`.
- 히트맵은 쪽빛 순차 팔레트 `--heat-0` … `--heat-5`. 라이트와 다크를 따로 둔다.

## 글꼴

- UI와 생성 텍스트: Pretendard Variable (SIL OFL 1.1). 1.3.9 배포본의 가변 woff2를 저장소에 둔다. 동적 서브셋 CSS는 모노레포 경로를 가리켜 단독으로 받기 어려워, 한글이 모두 들어 있는 가변 파일 하나를 셀프 호스트한다.
- 숫자·id: JetBrains Mono, `font-variant-numeric: tabular-nums`.
- 한국어 조판: `word-break: keep-all`, `overflow-wrap: anywhere`. 양쪽 정렬은 쓰지 않는다.

## 모션

| 상황 | 시간 |
|---|---|
| 호버·색 | 120ms, `cubic-bezier(0.2, 0, 0, 1)` |
| 탭·패널 | 200ms |
| 새 글자 | 140ms, 배경 잔상 600ms |
| 확률 막대 | 220ms |
| 히트맵 | 180ms에 가깝게 다시 그림 |
| 구조 스텝 | 280ms |

`prefers-reduced-motion: reduce`에서는 이동과 깜빡임을 끈다.

## 의미 색

임베딩과 보조 정보는 회색, 확률과 선택은 쪽빛, 어텐션은 히트맵 팔레트만 쓴다.
