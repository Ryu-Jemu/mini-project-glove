# Glove · KBO 야구 규칙 도우미

야구를 처음 보는 사람이 **인필드 플라이, 보크, 타점** 같은 규칙을 자연어로 질문하고, 상황별 예시와 답변 근거를 함께 확인하는 웹 애플리케이션입니다. 규칙 질문에는 PDF에서 찾은 내용을 우선 사용하고, 구단·순위·영상처럼 시점에 따라 바뀌는 질문은 설정된 데이터 소스와 도구를 사용합니다.

![인필드 플라이 질문에 대한 답과 근거를 펼친 실제 Streamlit 화면](docs/images/glove-rule-chat.png)

*실제 Streamlit 앱에서 시연용 합성 응답을 표시한 화면입니다. 화면의 답변과 근거 배지는 데모 입력으로 재현했습니다.*

## 기술 스택

| 영역 | 기술 | 역할 |
|---|---|---|
| 웹 | Streamlit | 대화, 구단 정보, 근거 배지와 원문 링크 |
| API | FastAPI, Uvicorn, SSE | 질문·검색 처리와 답변 이벤트 전달 |
| 검색 | Kiwi, BM25, pgvector, RRF | 한글 키워드와 임베딩 검색 결과 통합 |
| 저장·색인 | PyMuPDF, PostgreSQL, MinIO | PDF 파싱, 원본 객체와 청크 저장 |
| 답변·연동 | OpenAI, LangChain, Tavily, YouTube Data API | 구조화 답변과 선택형 검색 도구 |
| 개발·테스트 | Python 3.12, uv, Docker Compose, pytest | 로컬 인프라와 회귀 검증 |

## 아키텍처

```mermaid
flowchart LR
    PDF["규칙집 PDF"] --> Ingest["파싱 · 청킹 · 임베딩"]
    PDF --> Files[("MinIO · 원본 PDF")]
    Ingest --> Index[("PostgreSQL · 청크와 벡터")]
    UI["Streamlit · 질문과 구단 화면"] --> API["FastAPI · 질문 유형 분류"]
    API --> Rules["규칙 검색 · BM25 + 벡터 · RRF"]
    Index --> Rules
    API --> Tools["선택형 일정 · 웹 · 영상 도구"]
    Rules --> Answer["OpenAI · 구조화 답변"]
    Tools --> Answer
    Answer -->|"SSE · 답변과 출처"| UI
```

`make ingest`는 지정한 규칙집을 단위별로 나눠 색인합니다. 질문이 오면 API가 질문 유형을 판별하고, 규칙 검색의 키워드·벡터 순위를 합쳐 모델에 넣을 근거를 고릅니다. 답변 이벤트에는 근거 출처와 토큰 사용량이 포함됩니다. 배포 환경에서는 별도 FastAPI 프로세스 없이 Streamlit에서 서비스 계층을 직접 호출할 수도 있습니다. [설계 문서](docs/설계서v1.md)

## 주요 기능

| 기능 | 확인할 수 있는 내용 |
|---|---|
| 규칙 설명 | 규칙의 요점, 적용 상황, 예시와 근거 표기 |
| 구단 화면 | 홈구장과 연고지, 조회 가능한 순위, 저장된 투수·타자 기록 |
| 최신 정보 도구 | 선택한 설정에 따른 경기 일정, 하이라이트, 구장 주변 장소 |
| 답변 상태 | 규칙집·웹·모델 지식 등 출처 유형과 자료 부족 안내 |

![구단 홈구장 정보와 선수 명단을 보여 주는 실제 Streamlit 화면](docs/images/glove-club-view.png)

*구단 정보와 저장된 선수 기록을 표시한 실제 화면입니다. 캡처 환경에서는 실시간 순위 조회를 제한했습니다.*

## 실행 방법

Python 3.12를 관리하는 `uv`, Docker Compose v2, `git`, `make`와 OpenAI API 키가 필요합니다. macOS·Linux 터미널이나 Windows의 WSL2에서 다음을 실행합니다.

```sh
git clone https://github.com/Ryu-Jemu/mini-project-glove.git
cd mini-project-glove
cp .env.example .env
```

`.env`에 `OPENAI_API_KEY`를 입력한 뒤 초기 설정을 실행합니다. `make setup`은 PostgreSQL·MinIO를 기동하고 PDF 색인을 준비합니다. 색인과 실제 질문에는 API 사용료가 발생할 수 있습니다.

```sh
make setup
```

같은 저장소 경로에서 터미널을 두 개 열어 각각 `make api`, `make ui`를 실행합니다. 브라우저에서 `http://127.0.0.1:8501`을 열고 사이드바의 **인필드 플라이가 뭐야?** 버튼을 누릅니다. `make setup` 이후 컨테이너를 정지했다면 `make up`으로 다시 실행합니다. 로컬 설정과 장애 확인은 [팀 시작 안내](docs/팀_시작하기.md)에 있습니다.

| 설정 | 용도 |
|---|---|
| `OPENAI_API_KEY` | 규칙집 임베딩과 실제 응답 생성 |
| `TAVILY_API_KEY` | 웹·장소 검색에 사용하는 선택 설정 |
| `YOUTUBE_KBO_API_KEY` | 하이라이트 검색에 사용하는 선택 설정 |
| `GOOGLE_MAPS_EMBED_API_KEY` | 구장 주변 장소의 지도에 사용하는 선택 설정 |
| `APP_ACCESS_PIN` | 선택형 4자리 앱 접근 코드 |

## 검증

```sh
uv sync --locked
make test
```

`make test`는 실제 API 호출과 PostgreSQL을 사용하는 테스트를 제외합니다. 최초 실행 환경에서는 Python 의존성과 토크나이저 자료를 내려받을 수 있습니다. `make doctor`는 로컬 백엔드와 색인 설정을 점검하고, `make down`은 Docker 서비스를 정지합니다. README 실행 화면은 [GitHub Actions 검증 워크플로](.github/workflows/ci.yml)를 수동으로 실행해 다시 캡처할 수 있습니다.

## 프로젝트 구성

| 경로 | 내용 |
|---|---|
| [`ui/`](ui/) | Streamlit 앱과 API 클라이언트 |
| [`src/baseball/`](src/baseball/) | 검색, 질의 분류, 답변 생성, 데이터 도구와 API |
| [`data/`](data/) · [`prompts/`](prompts/) | 규칙·구단 자료와 답변 프롬프트 |
| [`tests/`](tests/) · [`evaluation/`](evaluation/) | 오프라인 테스트와 답변 품질 평가 |
| [`docs/`](docs/) | [설계](docs/설계서v1.md), [팀 시작 안내](docs/팀_시작하기.md), [배포](docs/배포.md) |

KBO 및 소속 구단과 별개인 학습 프로젝트입니다. 순위·일정·선수 기록은 네이버 스포츠, 구단 기본 정보는 위키백과를 참고했습니다.
