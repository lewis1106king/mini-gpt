# 데이터 라이선스

학습 코퍼스는 한국어 위키문헌의 퍼블릭 도메인 소설이다.

- 원문: 저작자 사후 70년이 지나 저작권이 소멸한 작품 (저작권법 제39조). 후보 목록은 위키문헌의 `{{PD-old-70}}` 계열 문서를 기준으로 골랐다.
- 위키문헌의 교정·편집·위키 문법으로 정리된 텍스트: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ko).
- 출처: https://ko.wikisource.org/ — 작품별 URL은 `training/data/sources.csv`.
- 정책: https://ko.wikisource.org/wiki/위키문헌:저작권_정책

기본 코퍼스는 산문 작가 11명이다. 김동인, 나도향, 현진건, 이광수, 이효석, 최서해, 김유정, 채만식, 강경애, 이해조, 이인직.

사망 연도는 널리 알려진 전기 연도다. 2026년 기준으로 1955년 이전 사망이면 보호기간이 끝난 것으로 보았다. 최종 포함 목록은 `sources.csv`에서 다시 확인할 수 있다.

정제본(`training/data/processed/`)을 재배포할 때도 같은 출처 표시와 CC BY-SA 4.0 조건을 지킨다. 코드는 MIT이며, 코드 라이선스가 코퍼스까지 덮지는 않는다.

원문 덤프와 API 원본 위키텍스트는 저장소에 넣지 않는다. `training/data/download.py`가 후보 제목만 받아 `prepare.py`가 정제한다.
