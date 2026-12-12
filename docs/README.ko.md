# Model Behavior Lab (한국어)

> **AI는 정말 설정한 대로 동작할까?**

Model Behavior Lab은 AI 서비스의 설정 — 어떤 모델을 골랐는지, 어떤 추론 수준(reasoning
effort)이 적용되는지 — 이 실제 응답 동작에 어떤 영향을 주는지 **재현 가능한 방식으로
실험**하고, **실제로 관측한 것만, 한계와 함께** 보고하기 위한 로컬 도구입니다.

첫 번째 실험은 ChatGPT 모바일 앱에 관한 것입니다. 모델 선택 메뉴에서 기본 모델을 고를 수
있고, 전송 버튼을 길게 눌러 메시지 하나에만 다른 모델을 고를 수도 있습니다. 두 설정이
다를 때(기본 *Instant*, 메시지별 *Pro*) 응답은 어느 쪽을 따를까요? 둘이 같을 때
(*Extra High*를 두 번) 무언가 달라질까요?

**이 프로젝트는 답을 미리 가정하지 않습니다.** 공식 문서로 확인한 사실, 가설, 실험에서
관측한 결과, 관측할 수 없는 것 — 네 종류의 진술을 구분하고, 모든 보고서는 각 진술이 어느
쪽인지 밝힙니다.

![합성 데모 데이터로 그린 대시보드의 조건 비교 화면. SYNTHETIC DEMO DATA 배너가 보인다](images/dashboard-demo.png)

<sub>**합성 데모 데이터**(`mblab demo`)로 그린 대시보드입니다. 값은 무작위이며 실제 모델이나 서비스에 대해 아무것도 말하지 않습니다. 이 저장소에 있는 관측 결과는 [Benchmark 01](#실험-결과)의 6회 실행뿐입니다.</sub>

[English README](../README.md) · [방법론 (영문)](methodology.md) · [실험 프로토콜 (영문)](experiment-protocol.md) · [기여 안내 (영문)](../CONTRIBUTING.md)

---

## 왜 만들었나

AI 클라이언트에는 모델이나 추론 수준을 고르는 방법이 여러 가지 있고, 그 설정들이 서로
어떻게 작용하는지가 늘 문서화되어 있지는 않습니다. 이에 대한 주장은 대개 일화("더 똑똑해진
느낌")이고, 벤치마크는 보통 *설정*이 아니라 *모델*을 비교하며 클라이언트·버전·실행 조건을
기록하지 않습니다.

"어느 설정이 적용되었나?"에 정직하게 답하려면 사전 등록된 프로토콜, 무작위 실행 순서,
클라이언트가 보여 준 것에 대한 구조화된 기록, 보수적인 통계, 그리고 데이터가 보여 줄 수
없는 것의 명시적인 목록이 필요합니다. 이 도구가 그것을 제공합니다.

## 하는 일과 하지 않는 일

**하는 일**

- 실험을 YAML로 정의합니다: 조건, 문제, 채점 규칙, 가설, 교란 요인. 실행 계획을 만들 때
  정의의 해시와 스냅샷을 저장하므로, 이후의 수정(예: 정답 변경)이 감지되고 보고됩니다.
- 시드 기반 무작위 실행 순서를 만듭니다(첫 실험: `4개 조건 × 6개 문제 × 3회 반복 = 72회`).
  파이썬 버전이 달라도 같은 시드면 같은 순서입니다.
- 관측 결과를 사람이 직접 기록합니다 — 대화형 CLI, 스프레드시트로 채우는 CSV, 로컬
  대시보드의 입력 양식 — 그리고 검증합니다(중복, 누락, 프롬프트 문구, 교란 요인, 앱 버전
  변경, 데모/실제 데이터 혼합, 개인정보).
- 응답을 자동 채점(정확 일치, 정규식, 수치, 날짜, 이름 순서)하거나 블라인드 수동 채점합니다.
- 같은 문제를 제공사의 **공식 API**(OpenAI Responses API)로 보내 한 모델의 추론 수준
  (`reasoning.effort`)을 비교합니다. 별도 실행 방식이며 실험도 따로 만듭니다(`mblab run-api`).
- 조건별로 불확실성과 함께 요약하고(Wilson/Newcombe 구간, 시드 고정 부트스트랩), 메시지별
  설정을 기준 조건과 명시적인 판정표로 비교하며, Markdown 보고서와 로컬 대시보드를 만듭니다.
- 작은 벤치마크를 관리합니다. 정답을 독립적으로 계산하는 고정 문제, 사람이 기록한 실행
  (기록하지 않은 값은 null), 그로부터 만든 보고서로 이루어집니다(`mblab benchmark`,
  [benchmarks/README.md](../benchmarks/README.md) 참고).

**하지 않는 일**

- ChatGPT 클라이언트를 자동 조작·스크래핑·가로채기하거나 비공개 API를 쓰지 않습니다.
- 서버 측 모델 식별자, 라우팅, 숨겨진 추론 토큰을 추론하지 않습니다. UI 실험에서는 관측할
  수 없는 정보이며, 보고서가 그 사실을 명시합니다. API 실험에서는 API가 알려 준 모델 id와
  토큰 수를 받은 그대로 기록할 뿐, 빈 값을 채우거나 짐작하지 않습니다.
- UI 결과와 API 결과를 합치지 않습니다. 서로 다른 환경이며 나란히 비교만 합니다.
- 합성 데이터와 관측 데이터를 섞지 않습니다. 데모 데이터는 사용자의 컴퓨터에서 생성되고,
  무작위이며, 나타나는 모든 곳에 **SYNTHETIC**으로 표시됩니다. 이 저장소의 관측 데이터는
  Benchmark 01(6회, [실험 결과](#실험-결과) 참고)뿐이며, 별도 형식으로 보관하고 실험
  데이터와 합치지 않습니다.

## 빠른 시작

Python 3.11 이상이 필요합니다.

```bash
git clone https://github.com/cynkai/model-behavior-lab.git
cd model-behavior-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dashboard]"
mblab --version
```

[uv](https://docs.astral.sh/uv/)를 쓴다면 `uv sync --extra dashboard` 후 명령 앞에
`uv run`을 붙이면 됩니다(예: `uv run mblab --version`). `uv.lock`에 CI에서 쓰는 정확한
버전이 고정되어 있습니다. `uv sync`는 지정한 extra만 남기고 나머지는 지우므로, 쓰는 extra를
모두 적으세요: `uv sync --extra dashboard --extra api`.

model-behavior-lab은 PyPI에 올라가 있지 않습니다. 위처럼 이 저장소에서 설치하거나
`pip install "git+https://github.com/cynkai/model-behavior-lab"`를 쓰세요.
`pip install model-behavior-lab`은 쓰지 마세요. PyPI에 그 이름의 패키지가 있더라도 이
프로젝트가 아닙니다. 최신 커밋 대신 릴리스를 설치하려면 태그를 붙이세요. 현재 릴리스는
`pip install "git+https://github.com/cynkai/model-behavior-lab@v0.2.0"`입니다
([CHANGELOG.md](../CHANGELOG.md) 참고). 보고서의 *Reproduction* 절에는 그 보고서를 만든
정확한 커밋이 적혀 있습니다.

### 1. 합성 데모 데이터로 체험하기

```bash
mblab demo demo-study            # 무작위 값, 모든 곳에 SYNTHETIC 표시
mblab validate -s demo-study
mblab analyze -s demo-study
mblab report -s demo-study       # demo-study/reports/report.md 생성
mblab dashboard -s demo-study    # http://localhost:8501
```

`mblab demo demo-study --force --seed 42`로 다른 시드의 합성 데모를 생성할 수 있습니다.
대상에 실제 관측 기록, 채점, 보류된 API 응답 또는 읽을 수 없는 실험 데이터가 있으면
새 디렉터리를 지정하세요. 같은 디렉터리의 메모 등 다른 파일은 보존합니다.

### 2. 실제 실험 진행하기

```bash
mblab init my-study              # 템플릿으로 my-study/experiment.yaml 생성
# my-study/experiment.yaml 수정: `platform`을 정하고, 선택지 이름을 앱에 보이는 그대로
# 옮겨 적습니다.
mblab pilot -s my-study          # 별도 파일럿 실험(24회): my-study-pilot/
mblab labels -s my-study-pilot   # 별칭을 정하기 전에 파일럿에서 관측한 라벨 확인
# my-study/experiment.yaml의 라벨과 observed_label_aliases를 고친 뒤 정의를 확정하세요.
mblab plan -s my-study           # 72회 실행을 시드 기반 무작위 순서로
mblab next -s my-study --copy    # 앱에서 맞출 설정 + 정확한 프롬프트(클립보드로 복사)
mblab record -s my-study         # 앱이 보여 준 내용을 한 회씩 입력
mblab status -s my-study         # 진행 상황과 다음 실행
mblab validate -s my-study
mblab analyze -s my-study
mblab report -s my-study
```

수집 전에는 `mblab pilot -s my-study --force`로 같은 파일럿을 갱신할 수 있습니다.
관측 기록, 채점 또는 보류된 API 응답이 있는 파일럿에서 다시 예행연습하려면
`--out 새-디렉터리`를 지정하세요.

스프레드시트가 편하다면 `mblab template -s my-study`로 계획된 실행마다 한 행인 CSV를 만들어
채운 뒤 `mblab import my-study/exports/entry-template.csv -s my-study`로 가져옵니다.
같은 빈 입력표를 다시 만들면 기존 파일이 유지됩니다. 새 시트는 `--out round-2.csv`로
만들고, 기존 파일을 비우고 교체하려는 경우에만 `--force`를 사용하세요.
대시보드의 *Run plan & recording* 화면에도 입력 양식이 있습니다. 앱 설정, 시간 측정, 무엇이
프로토콜 이탈인지 등 단계별 절차는 [experiment-protocol.md](experiment-protocol.md)에
있습니다.

## 명령어

대부분의 실험 명령은 `--study/-s DIR`을 받으며 기본값은 현재 디렉터리 또는 `$MBLAB_STUDY`입니다.
`mblab compare`는 실험 디렉터리 두 개를, `mblab benchmark`는 벤치마크 디렉터리를
인자로 받습니다. `mblab <명령> --help`로 전체 옵션을 볼 수 있습니다.

| 명령 | 하는 일 |
|---|---|
| `mblab init DIR [--task-pack FILE]` | 템플릿으로 `experiment.yaml` 생성. 로컬 JSON 문제 묶음으로 전체 과제를 교체할 수 있음 |
| `mblab tasks export -s STUDY` | 검증한 정의의 과제를 순서대로 JSON 문제 묶음으로 출력. 실행 데이터는 제외 |
| `mblab tasks plugins` / `mblab tasks build NAME --out FILE` | 설치된 데이터셋 플러그인을 조회하거나 하나를 실행해 새 JSON 문제 묶음 생성 |
| `mblab plan` | 무작위 실행 순서(`plan.json`) 생성, 정의 해시·스냅샷 저장 |
| `mblab status` | 읽을 수 있는 기록이 있는 실행 ID를 계획에 등록된 조건별로 한 번씩 집계하고, 다음 실행과 검증 요약을 표시 |
| `mblab next [--copy]` | 다음 실행: 클라이언트에서 맞출 설정과 정확한 프롬프트 |
| `mblab pilot` | 프로토콜을 미리 해 보고 앱이 표시하는 라벨을 확인하는 별도 파일럿 실험 생성(`<study>-pilot`, 반복 1회) |
| `mblab labels [--json]` | 등록된 수동 UI 실험에서 관측한 라벨 원문을 조건·표시 위치별로 집계합니다. 현재 정의에서 일치하는 선택지, 라벨 없는 회차 수, 집계에서 빠진 행 수도 표시합니다. |
| `mblab record` | 한 회를 대화형으로 기록(`--response-file`, `--paste`, `--run-id`, `--replace`) |
| `mblab run-api` | 공식 API 실험의 남은 회차를 OpenAI Responses API로 전송(`--dry-run`, `--limit N`, `--min-interval`, `--yes`). `api` 추가 설치와 `OPENAI_API_KEY` 필요 |
| `mblab cost -s STUDY --rates rates.json [--json]` | 로컬 요금표로 공식 API 토큰 비용 추정, 계산 가능 건수 표시. `--json`은 구조화된 JSON을 표준 출력으로 내보냄 |
| `mblab template` | 계획된 실행마다 한 행인 CSV 입력 양식 생성 |
| `mblab import FILE` | 채운 CSV, JSON 배열, JSON Lines 가져오기 — 모든 행이 유효해야만 가져옴(`--dry-run`, `--replace`, `--default-tz`) |
| `mblab validate [--strict] [--json]` | 정의·계획·기록·채점을 검사합니다. `--strict`는 경고도 실패로 처리하고, `--json`은 수집 현황과 심각도·코드별 진단 건수를 출력합니다. |
| `mblab grade export` / `mblab grade import SHEET [--dry-run] [--resume]` | 조건 정보를 뺀 블라인드 채점지를 만들고, 가져올 점수를 미리 확인하거나 새로 채점한 행을 이어서 저장합니다. |
| `mblab grade agreement -s STUDY` | 과제별 수동 채점 현황, 점수 일치도, 통과 여부 일치도 |
| `mblab analyze [--json FILE]` | 응답 채점 후 조건별 요약(불확실성 포함) |
| `mblab replications STUDY STUDY… [--json]` | 여러 수동 UI 실험의 조건별 분모와 실험별 비율의 중앙값·최솟값·최댓값 조회 |
| `mblab compare LEFT RIGHT [--json]` | 호환되는 수동 UI 실험 두 개를 읽기 전용으로 비교. `--json`은 구조화된 JSON을 표준 출력으로 내보냄 |
| `mblab api-trend -s STUDY [--json]` | 저장된 API 응답에서 모델 ID별 결과, 과제 커버리지, 관측 기간 조회 |
| `mblab trend -s STUDY [--json]` | 수동 UI 실험 하나의 관측을 클라이언트 버전과 조건별로 기술통계 요약. 읽기 전용이며 `--json`은 구조화된 JSON을 표준 출력으로 내보냄 |
| `mblab change-point -s STUDY --condition ID [--min-side N] [--json]` | 수동 UI 또는 API 실험에서 한 조건의 정답률이 변한 시점을 탐색 |
| `mblab export [--format csv\|json]` | 회차별 점수, 프로토콜에 따른 제외 여부, 표시 라벨과 위치를 내보냅니다. 무효이거나 읽을 수 없어 파일에서 빠진 행 수도 출력합니다. |
| `mblab report` | Markdown 보고서(`reports/report.md`). 내용이 다른 기존 보고서는 `--force` 없이 덮어쓰지 않고, `--check FILE`은 파일을 쓰지 않고 기존 보고서와 새로 만든 보고서를 비교 |
| `mblab manifest [--out FILE \| --check FILE]` | 실험 입력 파일의 SHA-256 해시를 JSON으로 출력하거나 새 파일에 저장하고, 받은 사본과 대조 |
| `mblab dashboard` | 실험 또는 벤치마크 디렉터리의 로컬 웹 대시보드(`dashboard` 추가 설치 필요) |
| `mblab demo DIR` | 합성 데모 실험 생성 |
| `mblab benchmark show DIR [--batch NAME] [--json]` / `mblab benchmark report DIR [--report ID] [--check 또는 --force]` | 선택한 회차의 실행을 채점합니다. `--json`으로 실행별 채점 결과와 조건·답변 항목별 집계를 출력합니다. 보고서 ID를 지정하면 해당 보고서만 처리하고, 생략하면 전체를 처리합니다. `--check`로 차이를 검토하고 `--force`로 기존 내용을 교체할 수 있습니다. |
| `mblab benchmark manifest DIR [--out FILE \| --check FILE]` | 벤치마크 정의와 실행 기록의 SHA-256 해시를 출력하거나 저장하고, 사본을 원본과 대조합니다. |

CSV의 시각에 UTC 오프셋이 없으면 `--default-tz +09:00` 또는 `--default-tz Asia/Seoul`처럼
시간대를 지정하세요. 시계 조정으로 같은 시각이 두 번 나타나거나 특정 시각이 생략되는 경우에는
기록된 시각을 확인하고 해당 행에 UTC 오프셋을 직접 입력하세요.

회차별 전송 시각과 기록 시각은 마이크로초까지 저장합니다. ISO 시각이 `.123456000Z`로
끝나면 정확히 저장할 수 있습니다. `.123456001Z`처럼 더 높은 정밀도가 필요하면 가져오기에서
해당 행을 알려주므로 원본을 확인할 수 있습니다. `+00:09:21`처럼 초를 포함하는 오프셋은
같은 순간을 가리키는 UTC 시각으로 저장합니다.

### 분석 JSON 읽기

`mblab analyze -s STUDY --json analysis.json`을 실행하면 Markdown 보고서의 근거가 되는
수치를 저장합니다. `pilot`은 예비 실험 여부를, `synthetic_data`는 합성 관측값 사용 여부를 표시합니다.

- `order_adherence`에는 순서를 비교할 수 있는 실행 쌍의 수(`pairs`), 역순인 쌍의
  수(`discordant`), 계획 순서를 따른 비율(`share`)이 담깁니다. 시각이 같은 두 실행은
  비교에서 제외하며, 비교할 쌍이 하나도 없으면 `null`입니다.
- 조건별 지표의 `position`은 기본 선택만 사용한 기준 조건을 0, 메시지별 선택을 사용한
  기준 조건을 1로 놓았을 때의 위치로, 0보다 작거나 1보다 클 수도 있습니다. 위치를 추정할 수 없으면 `null`이고,
  점추정치만 구할 수 있으면 `estimate`에 수치를 담고 `low`와 `high`는 `null`로 둡니다.
- `hypothesis_tallies`에는 가설별 판정 건수가 담깁니다. 방향을 예측한 가설에서 `matching`은
  예측과 일치한 판정 수이고, `usable`은 조건의 위치를 판별한 판정 수입니다. 차이가 없다고 예측했거나
  예측 패턴을 지정하지 않았으면 `matching`은 `null`입니다. 여러 지표가 같은 응답에서 나올 수 있습니다.
- `confounder_flags`는 조건별로 분석에 포함한 실행 수와 교란 요인별 표시 건수를 제공합니다.
  도구 사용처럼 실행마다 달라질 수 있는 교란 요인에 표시된 실행을 빼고 다시 분석하면
  `sensitivity`에 제외 건수와 사유, 바뀐 판정이 담깁니다.
  재분석 결과가 같으면 `changes`가 빈 목록이고, 재분석을 수행하지 않았으면 `sensitivity`가 `null`입니다.

### 로컬 문제 묶음 재사용하기

기존 실험의 과제를 내보내고, 필요하면 수정한 뒤 새 실험에 적용합니다.

```bash
mblab tasks export -s my-study > pack.json
mblab tasks validate pack.json
mblab init custom-study --task-pack pack.json
# 같은 문제 묶음을 공식 API 템플릿에도 적용할 수 있습니다.
mblab init custom-api-study --template openai-reasoning-effort --task-pack pack.json
# experiment.yaml의 메타데이터와 조건을 검토하고 확정한 뒤 계획을 만듭니다.
mblab plan -s custom-study
```

문제 묶음은 `schema_version: 1`과 비어 있지 않은 `tasks` 배열을 가진 로컬 UTF-8 JSON
객체입니다. 각 과제는 실험 정의와 같은 필드(ID, 제목, 프롬프트, 채점 규칙, 기준 답안,
선택적인 답안 예시와 과제 메타데이터)를 사용합니다. 내보내기는 현재 `experiment.yaml`만
읽고 검증하며 과제 순서를 보존합니다. 응답, 실행 기록, 채점 결과 등 실행 데이터는 포함하지
않습니다. 공유하기 전 프롬프트와 기준 답안을 확인하세요.

`mblab tasks export -s my-study --task T1 --task T3`으로 선택한 과제만 공유할 수
있습니다. 실험 정의의 과제 순서가 유지되며, 알 수 없는 ID가 있으면 문제 묶음을 출력하지
않습니다. 실험을 만들기 전에 `tasks validate`와 `init`에 같은 `--template`을 지정해
사용할 템플릿으로 기준 답안과 채점 예시를 검증하세요.

`--task-pack`은 두 기본 템플릿 모두에서 전체 과제 목록을 교체합니다. 내보낸 파일을 수정하거나
같은 스키마로 직접 만들 수 있습니다. 파일을 쓰기 전에 문제 묶음과 최종 실험 정의를 검증하며,
기준 답안과 채점 예시도 확인합니다. 적절한 템플릿을 선택하고 계획 생성 전에 제목, 가설,
조건, 플랫폼, API 설정이 새 과제에 맞는지 검토하세요.

데이터셋에서 문제 묶음을 생성하려면 신뢰하는 플러그인을 `mblab`과 같은 Python 환경에
설치하세요. `mblab tasks plugins`는 설치된 패키지의 이름과 버전을 보여줍니다.
예를 들어 등록 이름이 `arithmetic`이면 `mblab tasks build arithmetic --out pack.json`이
현재 사용자 권한으로 플러그인을 실행하고, 과제와 기준 답안을 검증한 뒤 새 파일에 저장합니다.
저장한 JSON만 있으면 플러그인이 없는 환경에서도 두 템플릿에 같은 과제를 적용할 수 있습니다.

새 디렉터리를 사용하세요. 계획, 실행 기록, 채점 결과 또는 보류된 API 응답이 있는 디렉터리는
`--force`를 지정해도 문제 묶음으로 초기화할 수 없습니다. 가져온 과제는 `experiment.yaml`에
복사되므로 이후 문제 묶음을 수정해도 실험은 바뀌지 않습니다. `mblab plan`은 그 과제를 정의
해시와 스냅샷에 고정합니다. 검증 범위는 [사전 등록 방법론](methodology.md#local-task-packs)을
참고하세요.

### 수동 UI 실험 두 개 비교하기

`mblab compare ios-study android-study`로 서로 다른 디렉터리에 있는 두 실험의
조건별 결과를 나란히 봅니다. 두 경로가 같은 디렉터리를 가리키면 같은 실험으로 처리합니다.
같은 서비스의 동일 플랫폼 실험과 iOS·Android·웹처럼 플랫폼이 다른 실험을 지원합니다.
두 실험 모두 `manual_ui`여야 하며, 올바른 실행 계획, 계획 이후 바뀌지 않은 정의,
검증을 통과한 기록이 필요합니다. 파일럿, 합성·관측 기록이 섞인 실험, 합성 실험과 관측
실험의 조합은 거부합니다. 합성 실험끼리 비교하면 합성 데이터 경고를 표시합니다.

과제 ID 전체와 각 과제의 프롬프트·채점 규칙·기준 답안이 같아야 합니다.
조건 ID 전체와 각 조건의 기본 선택·메시지별 선택에 쓰인 선택지 ID 및 라벨도 같아야 합니다.
반복 횟수, 과제와 조건의 나열 순서, 실험 메타데이터, 수집 기간은 달라도 됩니다.

새 디렉터리에 정의 파일만 복사해 두 번째 실험을 시작하세요. 계획을 만들기 전에 플랫폼을
변경한 뒤 해당 플랫폼에서 관측을 새로 수집합니다.

```bash
mkdir android-study
cp ios-study/experiment.yaml android-study/experiment.yaml
# 계획 생성 전에 android-study/experiment.yaml의 platform을 android로 수정합니다.
mblab plan -s android-study
mblab next -s android-study
mblab record -s android-study
# 계획된 실행의 기록을 계속한 뒤 비교합니다.
mblab compare ios-study android-study
mblab compare ios-study android-study --json
```

정확도와 과제 성공률은 실험별 분모로 계산합니다. 형식 실패는 정확도에서 오답으로 셉니다.
미완료·거절·오류 응답은 과제 성공률에서 실패로 셉니다. 수동 채점 대기 응답과 프로토콜
이탈은 두 비율에서 제외합니다. 채점된 과제 범위, 계획·기록 건수, 분석에 포함된 기록의
클라이언트 버전별 건수와 UTC 수집 시각, 검증 경고 코드와 건수도 표시합니다.
수집이 덜 끝났다면 이 정보와 비율을 함께 확인하세요. 분석 대상 관측 기록이 두 실험에서
일치하면 그 건수를 표시합니다. JSON의 `overlapping_included_records`에는 0건도 표시합니다.
명령은 읽기 전용이며 기록과 비율은 실험별로 유지합니다. 수집 기간, 클라이언트 버전,
계정, 사용량 제한도 비율에 영향을 줄 수 있어 차이를 플랫폼만의 효과로 해석할 수 없습니다.
자세한 규칙은 [비교 방법론](methodology.md#cross-study-manual-ui-comparison)(영문)에 있습니다.

### 여러 실험의 결과 요약

```bash
mblab replications ios-study android-study web-study --json
```

`compare`와 같은 프로토콜 검사를 통과하는 수동 UI 실험 두 개 이상을 지정하세요.
각 조건에 대해 실험별 정답률과 과제 성공률, 각 비율을 계산할 수 있었던 실험 수,
중앙값과 범위를 표시합니다. 예를 들어 두 실험에서 1개 중 1개, 9개 중 0개를 맞혔다면
실험별 정답률의 중앙값은 50%입니다. 분모가 0인 실험은 해당 지표에서 제외합니다.

같은 디렉터리를 두 번 지정하거나 서로 다른 실험에 정확히 동일한 포함 기록이 있으면
계산을 중단합니다. 전송 시각과 기록 시각은 같은 순간을 가리키면 UTC 오프셋 표기가
달라도 일치합니다. 실험들이 독립적으로 수집됐는지는 수집 이력으로 확인하세요.
JSON에는 실험별 경고, 관측 시각, 클라이언트 버전, 과제별 채점 건수도 있습니다.

### 한 실험의 클라이언트 버전별 추이

`mblab trend`는 `manual_ui` 실험 하나를 기록된 `client_version`과 조건별로 묶습니다.
올바른 실행 계획, 계획 이후 바뀌지 않은 정의, 검증을 통과한 기록이 필요합니다.
파일럿과 합성·관측 기록이 섞인 실험은 거부합니다. 합성 실험은 텍스트 출력에 배너를,
JSON에 플래그를 표시합니다.

```bash
mblab trend -s my-study
mblab trend -s my-study --json
```

버전 라벨의 앞뒤 공백을 제거하고 대소문자를 구분합니다. 누락된 라벨과 대소문자를
무시한 `unknown`은 미상 그룹으로 묶습니다. 검증과 보고서는 확인된 버전이 둘 이상일 때
버전 변경을 표시합니다. 이전 버전으로 돌아온 관측도 같은 라벨에
모두 포함합니다. 그룹마다 관측 건수, 최초·최종 전송 시각(UTC), 조건별 정확도와
과제 성공률의 개별 분모를 표시합니다. 채점된 서로 다른 과제 수를 함께 보여 주며,
JSON에는 과제별 채점 실행 건수도 담습니다. 전체 실험의 계획·기록·제외 건수와 검증
경고 건수를 함께 확인하세요. 유효한 계획에 기록이 없으면 버전 그룹도 없습니다.

알려진 버전들의 수집 구간을 모든 쌍에 대해 비교하며, 같은 시각과 번갈아 나타나는
관측도 구간 겹침으로 표시합니다. 버전별 결과를 합산하지 않으며 통계적 변화점 탐지를
수행하지 않습니다. 수집 기간, 과제 범위, 계정, 사용량 제한이 결과에 영향을 줄 수 있어
차이를 버전이나 플랫폼의 효과로 해석할 수 없습니다. 파일 쓰기나 서비스 요청은 없습니다.
자세한 규칙은 [추이 방법론](methodology.md#client-version-trends)(영문)에 있습니다.

### 한 조건에서 정답률이 변한 시점 탐색하기

```bash
mblab change-point -s my-study --condition A
mblab change-point -s my-study --condition A --min-side 5 --json
```

결과를 보기 전에 조건과 분할 전후에 필요한 최소 채점 건수를 정하세요. 기본값은 각 5건입니다.
명령은 프롬프트 전송 시각을 UTC로 정렬하고 같은 시각의 응답을 한쪽에 함께 둡니다.
출력에는 변화 후보를 사이에 둔 두 관측 시각, 전후의 정답 수와 채점 건수, 후보 시점 전체를
고려한 양측 순열검정 p값이 나옵니다. JSON에서는 전후의 과제별 정답 수와 채점 건수도 볼 수 있습니다.

가령 앞선 4건은 모두 쉬운 과제라 정답이고 뒤의 4건은 모두 어려운 과제라 오답이라면, 각 과제
안에서 결과를 재배치해도 정답률 차이가 그대로여서 p값은 1입니다(`--min-side 4`).
p값이 작더라도 수집 환경과 반복 측정 간 의존성을 함께 살펴보세요. 여러 조건이나 최소 건수를
바꿔 가며 탐색한 횟수에는 보정이 적용되지 않습니다. [검정 방법과 가정](methodology.md#accuracy-change-point-scan)

### 수동 채점의 평가자 간 일치도

점수를 가져온 뒤 `mblab grade agreement -s STUDY`를 실행하세요. Markdown 보고서와
대시보드의 과제 화면에서도 같은 과제별 집계와 일치율을 볼 수 있습니다.
`mblab analyze -s STUDY --json FILE`은 `grading_agreement`에 집계 수치를 저장합니다.

한 응답을 채점한 유효한 평가자들을 순서 없는 쌍으로 묶어 한 번씩 비교합니다.
평가자가 세 명이면 세 쌍이므로 평가자가 많은 응답의 비중이 커집니다. 점수 일치도는
점수가 같은지 비교하고, 통과 여부 일치도는 각 점수가 과제의 `pass_threshold` 이상인지
비교합니다. 기준이 2점이고 점수가 1, 2, 3점이면 점수 일치는 0/3, 통과 여부 일치는
1/3입니다.

응답의 통과 여부는 평가자 점수의 평균으로 판정합니다. 예를 들어 1.2점과 2.4점의
평균은 1.8점이므로 기준이 1.8점이면 통과합니다. 채점표에 저장 과정에서 값이
달라지는 점수가 있으면 `grade import`가 해당 행을 알려줍니다. 수정한 뒤 다시 가져오세요.

분석에 포함된 완료 응답을 집계합니다. 점수의 `max_points`가 채점 기준과 같아야 하며,
같은 실행과 평가자의 중복 점수는 모두 제외합니다. 블라인드가 아닌 점수도 포함합니다.
유효한 평가자가 0명이나 1명이면 비교 쌍이 없어 일치율을 대시(—)로 표시합니다.
이 기술통계만으로 채점의 정확성이나 신뢰성을 입증할 수 없습니다.
자세한 규칙은 [방법론](methodology.md#manual-inter-rater-agreement)(영문)에 있습니다.

## 실험 디렉터리

```text
my-study/
  experiment.yaml       # 사전 등록한 정의(데이터를 모으기 전에 고침)
  plan.json             # 무작위 실행 순서 + 정의 해시와 스냅샷
  records.jsonl         # 관측한 실행 하나당 한 줄
  records.jsonl.bak     # 기록을 교체할 때마다 남기는 직전 records.jsonl
  grades.jsonl          # 수동 채점 과제가 있을 때의 점수
  api-unrecorded.jsonl  # official_api 실험: 과금 가능성이 있어 확인이 필요한 시도
  grading/              # 블라인드 채점지(채점자용)와 키(채점자에게 주지 않음)
  reports/              # report.md(그리고 `mblab analyze --json`의 JSON)
  exports/              # 입력용 CSV, results.csv / results.json
  .mblab.lock           # 명령이 실험 파일을 쓰는 동안에만 존재
```

모든 데이터는 로컬 파일입니다. 데이터베이스나 서버 쪽 구성 요소는 없습니다.

- **실행이 사라지거나 두 번 기록되지 않습니다.** 실험 파일을 쓰는 모든 명령(`record`,
  `import`, 대시보드 입력 양식, `grade import`, `plan`, `run-api`)이 실험 단위 잠금 하나를
  잡고 그 안에서 파일을 다시 읽습니다. 동시에 실행해도 두 번째 명령은 기다리라는 안내를
  받고, 한쪽이 저장한 실행을 다른 쪽이 덮어쓰거나 다시 보내지 않습니다.
  입력 중에 계획이나 실험 정의가 바뀌면 새 계획을 확인한 뒤 저장하세요. CLI는 저장하지
  못한 입력을 `exports/` 아래의 별도 JSONL 파일에 남깁니다. 일괄 가져오기에서도
  저장 직전에 계획을 확인합니다.
- **손상된 줄은 지우지 않습니다.** 읽을 수 없는 줄은 그대로 두고, 파일을 다시 쓸 때는 직전
  파일을 `records.jsonl.bak`으로 남깁니다. `mblab validate`가 그 줄을 알려 줍니다.
- **기록은 계획과 맞아야 합니다.** 계획에 없는 실행이거나 실험·조건·선택·문제·반복 회차가
  계획과 다른 기록은 가져오지 않으므로, 파일럿 기록(실행 ID `pilot:…`)이나 다른 실험의
  파일이 섞여 들어올 수 없습니다. 이미 들어와 있는 그런 기록과 두 번 기록된 실행은 모든
  숫자에서 빼고 한계 항목에 개수를 적으며, 검증 오류가 있는 동안 보고서 맨 위에 배너가
  붙습니다. `official_api` 실험은 손으로 입력한 행을 받지 않습니다.
- **교란 요인과 실행 순서.** 도구 사용과 사용량 한도 알림은 매 실행마다 새로 묻고, 직전
  실행 값을 가져다 쓰지 않습니다. 교란 요인의 `recommended` 값이 아닌 값은 조건별 개수와
  함께 한계 항목에 적습니다(모든 실행이 같은 값이어도 마찬가지입니다). 알림이나 도구가
  있었던 실행을 빼고 메시지별 판정을 다시 하는 민감도 분석도 보여 줍니다. 계획된 무작위
  순서를 지킨 실행 쌍의 비율을 재서 보고합니다.
- **파일은 자기 형식을 밝힙니다.** `experiment.yaml`, `plan.json`, 그리고 모든 기록과
  점수에 `schema_version`이 있습니다. 나중 버전에서 추가된 필드는 값이 없으면 파일에 쓰지
  않으므로, 그 필드를 쓰지 않은 실험은 이전 버전에서도 읽힙니다. 더 새로운
  `schema_version`이나 모르는 필드·채점 방식을 만나면 추측하지 않고 그 파일이나 줄을
  거부하며, 업데이트하거나 철자를 확인하라고 안내합니다.
- **한 객체 안에서 필드 이름은 한 번만 씁니다.** 실험 정의나 벤치마크 YAML에 중복 키가
  있으면 해당 줄과 열을 표시하고 읽기를 중단합니다. YAML 앵커와 병합한 기본값에 대한
  명시적 재정의는 사용할 수 있습니다. 저장된 계획에 중복 JSON 키가 있으면 계획을 거부합니다.
  실행 기록·채점·보류된 API 시도의 JSONL에서 키가 중복되면 `mblab validate`가 해당 줄
  번호를 알려주고 분석에서 그 줄을 제외합니다.
- **수집 현황 확인.** `mblab validate`는 등록 당시 정의와 대조해 조건·과제·반복 조합이
  각각 한 번씩 있고 설정이 일치하는지 검사합니다. API 실행은 미리보기와 전송 직전에 이 검사를
  수행합니다. 보고서와 `mblab analyze --json FILE`에서 미수집 실행은 해당 ID가 있는
  읽을 수 있는 행이 한 건도 없는 실행입니다. 중복 행, 읽지 못한 행, 프로토콜 이탈은 따로 표시합니다.
  API 분석 대상 실행끼리 응답 ID가 겹치면 모두 분석과 블라인드 채점에서 제외합니다.
  토큰 합계는 프로토콜 이탈 기록까지 대조해 응답 ID가 겹친 기록을 모두 제외합니다.
  API가 `failed`를 반환했는데 파일에는 `completed`로 적힌 경우처럼 두 상태가
  모순되면 가져오기를 중단합니다. 이미 저장된 충돌 기록은 `mblab validate`에서
  알려주고 성과 분석과 채점에서 제외합니다. 해당 기록의
  입력·출력 토큰 수가 모두 있고 사용량 집계 조건을 충족하면 토큰 합계에는 반영합니다.
- **등록한 선택값 유지.** `experiment.yaml`에서 기본 선택, 메시지별 선택, 선택 메뉴의 표시명이나
  추론 강도를 바꾸면 수집을 중단하고 해당 조건의 기록을 분석과 채점 결과 내보내기에서 제외합니다.
  실험 ID·버전, 서비스, 플랫폼, 실행 방식이나 API 요청 설정을 바꾸면 모든 조건에 적용됩니다.
  `mblab validate`로 변경 사항을 확인하고 등록 당시 설정을 복원하면 원본 기록을 다시 분석할 수
  있습니다. 새 설정으로 수집할 때는 별도 실험을 만드세요.
- **보고서 재현.** 보고서에는 실행 순서를 포함한 전체 등록 계획의 해시가 남습니다.
  보고서를 만들거나 확인하는 중에 입력이 바뀌면 기록 작업이 끝난 뒤 다시 실행하세요.
  예전 보고서는 재현 절에 적힌 코드 버전으로 확인할 수 있습니다. 분석·내보내기·템플릿·보고서의
  출력 경로로 현재 실험의 입력 파일이나 기록 백업을 지정하면 저장을 중단합니다.
- **기록이 생기면 계획은 바꾸지 않습니다.** 실행 기록·채점·API 시도 기록 중 하나라도 생기면 계획을
  고정합니다. 수집 후 `plan.json`을 잃어버렸다면 백업에서 원본을 복원하세요. 기록마다 수집 당시 `experiment.yaml`의 해시가 남고,
  보고서는 계획 이후 바뀐 항목을 적습니다.
- **채점 후 기록 정정.** 점수가 저장된 실행의 과제, 프롬프트, 응답은 보호됩니다.
  관측 시각 등의 메타데이터는 정정할 수 있습니다. 답변 자체를 고쳐 다시 채점하려면
  원본을 보관하고 복사본에서 해당 실행의 점수를 모두 제거한 뒤 기록을 정정하고
  새 블라인드 채점지를 내보내세요. API 실험에서 계획된 실행의 점수만 남고 응답 기록이
  사라졌다면 원래 기록을 복원하거나 점수를 정리한 후 전송을 재개하세요.
- **블라인드 채점.** 내보내기는 기존 채점지와 키를 보존합니다. 다음 회차는
  `mblab grade export -s my-study --out-dir round-2`로 별도 폴더에 만드세요.
  검증된 채점지에서 가져온 새 점수에는 채점자가 본 자료의 해시가 저장됩니다. 루브릭,
  통과 기준, 응답 등이 달라지면 `mblab validate`에서 해당 실행을 확인할 수 있습니다.
  원래 자료를 복원하면 분석과 평가자 간 일치도에 그 점수가 다시 반영됩니다.
  해시가 없는 과거 점수에는 기존 검사 기준이 적용됩니다.
  같은 채점지에 점수를 더 입력했다면 원래 키를 사용하세요.
  `mblab grade import SHEET -s my-study --resume --dry-run`으로 새 점수, 이미 저장된
  점수, 점수가 빈 행 수를 확인한 뒤 `--dry-run`을 빼고 저장하세요. 기존 점수, 메모,
  만점, 블라인드 여부, 채점 자료 중 하나라도 다르면 전체 가져오기가 중단됩니다.
  자료 해시가 없는 예전 점수는 이미 저장한 행의 점수 칸을 비우고 나머지 행을 가져오세요.
- **스프레드시트.** mblab이 쓰는 CSV(입력용 템플릿, 블라인드 채점지, 결과 내보내기)는
  스프레드시트 앱이 바로 읽을 수 있도록 BOM이 붙은 UTF-8입니다. 저장할 때도 "CSV UTF-8"로
  저장하세요. 가져올 때 `prompt_text`가 계획된 프롬프트와 다르면, 그 행에
  `protocol_deviation`이 적혀 있지 않은 한 거부합니다. 이탈을 명시하면 보낸 프롬프트의
  들여쓰기와 줄바꿈도 그대로 저장합니다. 새 입력표에는 등록 계획과 실험 정의를 식별하는
  `template_plan_sha256`, `template_definition_sha256` 열이 있습니다. 두 열을 유지하세요.
  입력한 행 중 하나라도 다른 버전에서 가져왔으면 전체 저장을 중단합니다. 두 열이 없는 예전
  입력표는 기존처럼 실행 필드와 프롬프트로 확인합니다. 입력용 템플릿과 채점지의 열 이름은
  각각 달라야 하며 모든 행의 셀 수는 머리글과 같아야 합니다. 입력 시트는 긴 응답도 읽으며,
  따옴표로 묶은 응답 안의 CR, LF, CRLF 줄바꿈을 그대로 보존합니다. 쉼표나 줄바꿈이 들어간 셀은
  큰따옴표로 감싸세요. 메모만 입력한 관측 행에도 시각이 필요합니다. JSON 기록과 블라인드
  채점 키의 각 객체 안에서 같은 키 이름을 두 번 쓰면 가져오기를 중단합니다.
- **관측 기록 가져오기.** `mblab template`의 입력 양식이나 원본 `records.jsonl`을 사용하세요.
  `mblab export`의 채점 결과 CSV에는 기록자 등 일부 수집 정보가 빠져 있어 입력용으로 가져올 수 없습니다.
  직접 만든 CSV에 플랫폼, 실행 방식, 실험 버전 또는 블록 번호를 적으면 계획과 일치해야 합니다.
  교란 요인은 `confounder.<id>` 열에 입력하고, 기록하지 않은 칸은 비워 두세요.
  CSV와 JSON 모두 정의에 없는 교란 요인 ID나 허용 목록 밖의 값이 있으면 전체 가져오기를 중단합니다.
- **내보낸 CSV에는 수식이 없습니다.** 스프레드시트는 `=`, `+`, `-`, `@`, 탭, 캐리지 리턴으로
  시작하는 칸을 수식으로 실행하므로, `=HYPERLINK(...)` 같은 응답이 파일을 여는 순간 동작할
  수 있습니다. mblab은 이런 텍스트 앞에 아포스트로피를 붙여 써서 텍스트로 보이게 합니다
  (`-3.5` 같은 숫자는 그대로 둡니다). 가져올 때는 도구가 채워 준 칸에서 수식 해석을
  막기 위해 덧붙였던 작은따옴표를 제거합니다. 새 입력표의 `literal_entry_fields` 열과
  새 블라인드 채점지의 키를 유지하면
  직접 입력한 답변, 표시 라벨, 채점자 ID, 메모 앞의 작은따옴표가 보존됩니다.
  예전 시트는 기존 방식으로 읽습니다. 직접 만든 CSV나 예전 입력표에 원문을 입력했다면
  `mblab import`에 `--literal-entry-text`를 지정하세요. 수정한 프롬프트가 템플릿에서
  작은따옴표를 덧붙인 셀과 글자까지 같다면, 직접 만든 CSV에 원문과 `protocol_deviation`을
  기록하고 이 옵션으로 가져오세요. 대시보드는 실험 파일의 텍스트를 적힌 그대로 보여 줍니다.

## 첫 번째 실험

**ChatGPT Model Selection Override Experiment** — 기본 템플릿
[`chatgpt-model-selection-override`](../src/mblab/templates/chatgpt-model-selection-override.yaml).

| 조건 | 기본 선택 | 메시지별 선택(전송 버튼 길게 누르기) | 역할 |
|---|---|---|---|
| A | Instant | — | 대조 |
| B | Pro | — | 대조 |
| C | Instant | Pro | 검증(H1은 C가 B처럼 동작한다고 예측) |
| D | Pro | Instant | 검증(H1은 D가 A처럼 동작한다고 예측) |

- **H1** — 두 선택이 다르면 응답은 메시지별 선택을 따른다. **H1-alt** — 기본 선택을
  따른다. 어느 쪽도 가정하지 않습니다.
- 자동 채점되는 6개 문제(경과 시간, 날짜 계산, 글자 수 세기, 좌석 퍼즐, 자릿수 합 세기,
  코드 추적). 모든 정답은 [`tests/test_template_answers.py`](../tests/test_template_answers.py)에서
  독립적으로 다시 계산해 검증합니다.
- 3회 반복 → 72회, 매번 새 대화, 블록 단위 무작위 순서. 72회는 탐색적 규모이며 통계적
  검정력을 기준으로 정한 표본 크기가 아닙니다.

조건 추가는 항목을 추가하는 것으로 끝납니다. 템플릿에 *Extra High + Extra High*(같은
설정 중첩)와 *Extra High + Instant* 예시가 주석으로 들어 있습니다.

## 실험 결과

### Benchmark 01: ChatGPT Model Selection Override — Preliminary Results

처음으로 관측한 실행입니다. 제약 조건 추론 문제 하나(여덟 작업을 여덟 규칙에 맞게 순서
짓기)를 2026-11-22 ChatGPT 태블릿 앱에서 같은 프롬프트로, 기본 선택과 메시지별 선택의
조합 여섯 가지에 보냈습니다. **조건마다 1회, 모두 6회**입니다. 탐색적인 예비 결과이며 어떤
모델의 성능 측정이 아닙니다.

| 조건 | 기본 선택 | 메시지별 선택 | 답한 경우의 수(검증값: 23) | 세 답 모두 정답 |
|---|---|---|---|---|
| A | Instant | — | 20 | 아니요 |
| B | Pro | — | 23 | 예 |
| C | Instant | Pro | 23 | 예 |
| D | Pro | Instant | 25 | 아니요 |
| E | Extra High | — | 23 | 예 |
| F | Extra High | Extra High | 23 | 예 |

- 모든 응답이 사전순 첫 번째 순서(`ACBDEFGH`)와 또 다른 유효한 순서를 맞혔습니다. 틀린 두
  응답은 모두 경우의 수에서 틀렸습니다. A는 A로 시작하는 유효한 순서 9개 중 6개만 셌고,
  D는 C로 시작하는 순서를 8개가 아니라 10개로 셌습니다.
- C는 B와, D는 A와 결과가 같았습니다. H1(메시지별 선택이 적용된다)이 예측하는 패턴입니다.
  F는 E와 같았습니다. 조건마다 1회뿐이라 어떤 모델이 응답했는지는 알 수 없고, 6회 중
  4회는 어떤 모델이나 설정의 정확도도 아닙니다.
- 정답은 입력한 값이 아니라 계산한 값입니다. [`task_ordering.py`](../src/mblab/task_ordering.py)가
  40,320가지 순서를 모두 검사하고, [`tests/test_task_ordering.py`](../tests/test_task_ordering.py)가
  규칙을 따로 한 번 더 적어 그 결과를 검사합니다.

전체 보고서(영문): [benchmarks/benchmark-001-constraint-reasoning/reports/preliminary.md](../benchmarks/benchmark-001-constraint-reasoning/reports/preliminary.md).
실행 기록은 [`runs.jsonl`](../benchmarks/benchmark-001-constraint-reasoning/runs.jsonl)에 있습니다. 응답 전문은 남기지 않아
실험자가 정리한 요약을 담았고, 기록하지 않은 값(기기 모델, 앱 버전, 시각)은 null입니다.
직접 확인하려면:

```bash
mblab benchmark show benchmarks/benchmark-001-constraint-reasoning
mblab benchmark report benchmarks/benchmark-001-constraint-reasoning --check
mblab dashboard -s benchmarks/benchmark-001-constraint-reasoning
```

조건마다 2회씩 더(모두 18회) 실행할 계획입니다. 새 실행으로 추가하고 두 번째 보고서를
만들며, 이 보고서는 그대로 둡니다. 저장 방식: [benchmarks/README.md](../benchmarks/README.md)(영문).

## 공식 API 실험 (추론 수준)

두 번째 기본 템플릿 [`openai-reasoning-effort`](../src/mblab/templates/openai-reasoning-effort.yaml)는
공식 OpenAI 파이썬 SDK와 Responses API로 **한 모델**의 `reasoning.effort`(low / medium /
high)를 UI 실험과 같은 6개 문제로 비교합니다(조건 3 × 문제 6 × 반복 3 = 요청 54회).

```bash
pip install -e ".[api]"                     # 또는: uv sync --extra api --extra dashboard
mblab init api-study --template openai-reasoning-effort
# api-study/experiment.yaml에서 api.model과 그 모델이 받는 추론 수준을 정합니다.
mblab plan -s api-study
mblab run-api -s api-study --dry-run       # 보낼 요청을 모두 출력. 전송·비용 없음
export OPENAI_API_KEY=...                   # 환경 변수에서만 읽고 저장하지 않음
mblab run-api -s api-study --limit 6       # 보내기 전에 확인. 다시 실행하면 이어서 진행
mblab analyze -s api-study
mblab report -s api-study
```

- **비용.** 모든 요청은 키 소유 계정에 과금됩니다(입력·출력 토큰, 추론 토큰은 출력으로
  계산). 추론 수준이 높을수록 보통 토큰이 늘어납니다. `mblab cost`는 사용자가 제공한
  요금표로 기록된 토큰의 비용을 추정합니다(아래 참고). 사전 등록한 `max_output_tokens`가 요청마다 상한이 되고, 상한에 닿은 응답은 *incomplete*로
  기록·보고됩니다. 시간이 초과되거나 연결이 끊긴 요청은 이미 과금됐을 수 있으므로
  재시도하지 않고 그 실행을 보류합니다(아래 참고). 아예 연결하지 못한 경우, 사용량 제한,
  서버 오류는 재시도합니다.
- **기록하는 것.** 요청 내용은 계획과 정의 해시로 정해집니다. 응답에서는 모델 id, 상태,
  되돌려 준 추론 수준, 서비스 등급, 미완료 사유, 토큰 사용량(추론 토큰 포함)을
  `api_reported`에 받은 그대로 복사합니다. API가 주지 않은 값은 비워 둡니다. 지연 시간은
  클라이언트 타이머(`client_timer`)로 잽니다. 상태가 없어도 반환된 필드가 하나라도 있으면
  API 값이 있는 실행으로 집계합니다. 토큰 수 0도 측정값에 포함됩니다.
  추론 토큰이 출력 토큰보다 많거나 보고된 합계가 맞지 않으면 `mblab validate`가
  경고합니다. 해당 응답의 토큰 수는 중앙값·조건 비교·합계·비용 추정에서 제외합니다.
  과제 점수는 기존 기준으로 집계하고, 실행별 내보내기에는 원래 수치와
  `token_usage_problem`을 함께 남깁니다.
- **안전.** 키는 `OPENAI_API_KEY`에서만 읽어 SDK에 바로 넘기고, 출력하거나 파일에 쓰지
  않습니다. 요청은 `store=false`, 간격 제한(`--min-interval`, 기본 1초), 계획 순서로
  보냅니다. 각 응답을 저장한 뒤 다음 요청을 보냅니다. 전송 간격이나 재시도 대기 중에
  Ctrl+C를 누르면 다음 요청은 대기 상태로 남습니다. 계획 이후 `experiment.yaml`이 바뀌면 전송을 거부합니다.
- **보류된 실행.** SDK 요청 도중 Ctrl+C를 누르거나 응답을 기다리다 연결이 끊기면 서버의
  처리 여부를 알 수 없습니다. 이때 `api-unrecorded.jsonl`에 사유를 남기고 기본 재개 시
  해당 실행을 건너뜁니다. 응답 변환이나 저장에 실패하면 확인 가능한 응답 ID, 상태, 토큰
  수도 남깁니다. 저장 오류 뒤에는 두 파일을 확인하세요. `records.jsonl`에 읽을 수 있는
  실행 기록이 있으면 재전송 옵션을 줘도 건너뜁니다. 보류 기록까지 저장하지 못했다면 재개
  전에 API 제공자의 사용 내역과 두 파일을 확인하세요. `mblab status`, `mblab next`, 대시보드는
  보류된 실행을 보여 주고 `run-api`가 다음에 보낼 실행을 가리킵니다. 전송 전 검사에서
  문제가 발견되면 각 도구가 이유를 표시합니다. 진행 현황과 등록된 계획은 계속 조회할 수
  있고, `next --copy`는 프롬프트를 복사하기 전에 종료 코드 2를 반환합니다.
  `mblab run-api --resend-unrecorded`는 새 요청을 보내며 추가 요금이 발생할 수 있습니다. 보고서는
  저장된 응답이 하나도 없을 때도 보류된 시도를 표시하고, 입력·출력 토큰 수가 기록된
  건수를 각각 보여 줍니다. `mblab analyze --json`의 `environment.api_unrecorded`에는
  시도별 입력·출력 토큰 수만 담고, 없거나 유효하지 않은 값은 `null`로 표시합니다.
  전송 직전에 등록 계획을 다시 확인하며,
  미리보기 이후 보류 시도가 늘어난 실행은 새로 확인해야 재전송할 수 있습니다. 실험을 공유할 때 `api-unrecorded.jsonl`도 함께
  공유하세요.
- **UI와 API.** 한 실험은 한 실행 방식만 씁니다. API 결과는 이 계정과 모델 id로 API를 쓴
  결과이지 ChatGPT 앱에 대한 결과가 아니며, UI 실험과 나란히 비교할 뿐 합치지 않습니다.

### API가 반환한 모델 ID별 결과

```bash
mblab api-trend -s api-study
mblab api-trend -s api-study --json
```

등록된 API 실험 하나에서 모델 ID별 관측 기간(UTC), SDK 버전, 서비스 티어를 확인할 수
있습니다. 각 조건의 정답률과 과제 성공률을 요청한 추론 강도와 함께 표시합니다. 모델 ID가
비어 있는 응답은 별도로 묶고, 알려진 모델 ID들의 관측 기간이 겹치면 표시합니다. JSON에는
과제별 채점 건수와 추론 강도 회신이 누락되거나 요청과 달랐던 건수도 담깁니다. 저장된
기록만 읽으므로 API 호출이나 비용이 발생하지 않습니다. 같은 ID에서도 제공자의 구현이
바뀔 수 있고 과제나 수집 기간도 결과에 영향을 줄 수 있습니다.

`mblab analyze`, 보고서, 대시보드에서도 추론 강도 회신의 누락과 불일치를 따로 표시합니다.
예를 들어 `high`를 요청했을 때 공백만 돌아오면 누락, `low`가 돌아오면 불일치로 셉니다.
실행별 내보내기에는 API가 보낸 원문이 남습니다.

### 토큰 비용 추정

`mblab cost -s api-study --rates rates.json`은 공식 API 실험과 로컬 요금표를 읽고,
조건별·실험 전체의 계산된 건수/기록 건수와 잠정 소계를 보여 줍니다. `--json`을 붙이면
구조화된 JSON을 표준 출력으로 내보냅니다. 파일을 쓰거나 제공사 API를 호출하지 않습니다.

백만 토큰당 단가는 십진수 문자열로 적습니다. 아래는 형식을 보여 주는 가상의 USD 요금표입니다.

```json
{
  "currency": "USD",
  "rates": [
    {
      "model": "example-model",
      "service_tier": "default",
      "input_per_million": "2",
      "cached_input_per_million": "0.5",
      "output_per_million": "6"
    }
  ]
}
```

모델과 서비스 등급은 `api_reported`에 기록된 값과 정확히 맞춰야 합니다. 수집 날짜에 관계없이
하나의 요금표가 모든 기록에 적용되며, 결과에는 요금표 원본 바이트의 SHA-256이 포함됩니다.
이 예시에서 입력 1,000토큰(캐시 200토큰 포함), 출력 100토큰의 비용은
`(800 × 2 + 200 × 0.5 + 100 × 6) / 1,000,000 = 0.0023 USD`입니다.
추론 토큰은 이미 출력 토큰에 포함되어 있습니다.

비용 추정은 먼저 등록한 계획을 검증합니다. 계획 파일이 손상됐다면 원본 `plan.json`을
복원한 뒤 계산하세요. 과제 이름을 바꾸거나 현재 정의에서 과제를 삭제해도 등록 계획에
대응하는 기록은 집계됩니다. 프로토콜 이탈이나 오류 응답도 계산 대상입니다. 보류된 응답,
읽을 수 없는 줄, 계획에 대응하지 못하는 기록, 범위 밖 기록은 건수를 표시하고 비용 계산에서
제외합니다. 보고된 응답 ID가 같은 기록은 모두 제외합니다. 사용량 누락·오류 또는 일치하는
요금이 없는 경우는 미상으로 남기며, 계산된 비용 0과 구분합니다. 캐시 입력 토큰 수가 없어도
입력·캐시 입력 단가가 같거나 입력 토큰이 0이면 계산할 수 있습니다. 지정한 토큰 단가 외의
실제 청구 항목은 추정하지 않습니다. 계산과 집계 규칙은
[방법론](methodology.md#token-cost-estimates)(영문)에 있습니다.

## 대시보드

`mblab dashboard -s <실험 디렉터리>`는 로컬 [Streamlit](https://streamlit.io) 앱을
실행합니다. 기본적으로 `localhost`에서만 접속을 받고(바꾸려면 `--address`를 명시),
Streamlit 사용 통계 전송은 끈 상태로 시작합니다. 화면 구성:

- **Overview** — 연구 질문, 사전 등록 가설, (있다면) 공식 문서 사실, 수집 진행 상황, 환경,
  검증 결과
- **Run plan & recording** — 무작위 실행 순서, 다음 실행의 설정, 복사 버튼이 있는 정확한
  프롬프트, 입력 양식(데모 실험에서는 비활성)
- **Condition comparison** — Wilson 구간이 있는 정확도, 측정 방법별 응답 시간 분포,
  표시된 모델 라벨 분류, 메시지별 선택 대 기본 선택 판정, 가설별 집계, 조건 간 차이
- **Task-level results** — 문제별 정확도 히트맵과 모든 반복 실행 결과(아직 기록하지 않은
  실행 포함)
- **Individual responses** — 개별 실행을 걸러 보고 채점 근거와 함께 읽기
- **Methodology & limitations** — 관측 가능/불가능한 것, 주장 원장(claims ledger),
  채점 규칙, 통계, 재현 정보

차트는 기록된 데이터로만 그립니다. 데이터가 없으면 빈 차트나 견본 차트 대신 그 사실을
알립니다. 모든 차트에는 표 보기가 있습니다.

## 방법론 요약

전체 내용은 [methodology.md](methodology.md)(영문)에 있습니다.

| 직접 관측(수동 UI) | 이 실험에서 관측 불가 |
|---|---|
| 보낸 프롬프트와 표시된 응답 텍스트 | 응답을 만든 서버 측 모델 |
| 클라이언트가 표시한 모델 라벨(원문 그대로) | 라우팅, 자동 전환, 대체(fallback) |
| 생각 중 표시 여부와 표시된 시간 | 숨겨진 추론 토큰이나 연산량 |
| 스톱워치로 잰 응답 시간(낮은 정밀도) | 계정에 적용된 서버 측 실험(A/B 테스트) |
| 앱 버전, 플랫폼, 날짜, 선언된 교란 요인 | |

- **사전 등록.** 채점 규칙, 라벨 별칭, 가설은 `experiment.yaml`에 있고 실행 계획에 해시로
  묶입니다. 정답이 자기 채점 규칙을 통과하지 못하거나, 미리 적어 둔 답 예시(정답·오답·해석
  불가)가 적힌 대로 채점되지 않으면 정의 자체가 거부됩니다. 표현만 다른 정답("Ben, Cho, Eun,
  Dev, and Ana", "It prints (37, 13)")은 정답으로 채점됩니다.
- 순서 문제의 각 이름은 따로 한 번씩 나와야 합니다. `New York, York`이 정답이면
  `New York`만 적은 답은 이름 하나가 빠진 것으로 처리합니다. 수치 두 개를 요구할 때
  `(37,130)`과 `(37, 130)`은 같은 답입니다. 정규식 과제의 서로 다른 답 개수는
  추출한 답의 대소문자와 공백을 보존해 계산합니다.
- **숫자 답안.** `-.5`는 `-0.5`로, `2.3e1`은 `23`으로 읽습니다. 같은 수를 다르게 표기한
  답안은 하나로 세고, `1000000`과 `1000001`처럼 값이 다른 답안은 구별합니다. 이전 버전에서
  만든 수치 과제 보고서는 이 변경으로 정답률이나 서로 다른 답안 수가 달라질 수 있습니다.
- **입력한 숫자.** `1,050` 같은 시간은 1050인지 1.05인지 모호하므로 1000배 작게 저장하지
  않고 거부합니다. `12,5`와 `12.5`는 둘 다 12.5입니다.
- **지표.** 정확도(형식 실패는 오답으로 세고 따로도 보고), 작업 성공률(오류·거부도 실패로
  셈), 측정 방법별 응답 시간(서로 합치지 않음), 생각 중 표시 비율, 표시 라벨 분류.
- **통계.** 95% Wilson 구간, 비율 차이는 문제별로 표준화한 층화 Newcombe 구간(문제마다
  누락·미완료가 고르지 않아도 비교가 기울지 않게), 중앙값 차이에는 시드 고정 퍼센타일
  부트스트랩을 사용합니다. 비율을 비교할 때는 모든 비교 조건에서 관측된 문제만
  포함합니다. 메시지별 선택을 평가할 때는 두 기준 조건과 공통인 문제를 사용합니다.
  이렇게 센 관측이 한 조건이라도 5개 미만이면 자료 부족으로 표시합니다. 구간은
  응답이 독립이라고 가정하며 해당 문제 집합에만 적용됩니다. 차이나 신뢰구간의 경곗값이
  반올림으로 0처럼 보일 때는 자릿수를 늘려 부호를 표시합니다.
- **메시지별 선택 대 기본 선택.** 예를 들어 C(Instant + Pro)에서, 어떤 지표가 어느 선택이
  적용되었는지를 가리킬 수 있으려면 먼저 두 기준 조건(A와 B)이 그 지표에서 구별되어야
  합니다. 구별되지 않으면 결과는 *references not distinguishable*입니다. 구별되면 차이의
  구간이 사전 등록한 동등성 마진(기본값: 두 기준 차이의 절반) 안에 들어올 때만
  *consistent with the per-message selection* 또는 *consistent with the default*이고, 두
  기준 모두와 다르면 *between the two references* 또는 *differs from both*, 그 밖에는
  *inconclusive*이며, 결코 "증명됨"이 아닙니다. 0(기본 선택 기준)에서 1(메시지별 선택
  기준) 사이의 위치 값이 조건이 어디쯤인지 보여 줍니다. 신뢰수준, 최소 표본 수, 마진은
  `experiment.yaml`의 `analysis:`에서 정하고 계획에 저장합니다. YAML을 수정하거나
  명령줄 옵션을 사용해 실제 계산값이 등록값과 달라지면 탐색적 분석으로 표시됩니다.
- **표현 규칙.** 보고서는 "~와 일치한다(consistent with)", "구별되지 않는다", "관측할 수
  없다"라고 씁니다. 생성된 문장에 "proves", "confirms" 같은 단어가 있으면 테스트가
  실패합니다.

## 데이터, 개인정보, 서비스 이용 조건

- 자동화는 없습니다. 공식 앱을 직접 조작하고 보이는 것을 입력합니다. 스크래핑, 네트워크
  요청 가로채기, 역공학, 비공개 API 사용은 없습니다.
- 자동 수집은 없습니다. 입력한 내용만 로컬 파일에 저장됩니다. 대시보드는 `localhost`에서만
  접속을 받고, Streamlit 사용 통계를 끈 상태로 실행됩니다.
- 새 대화와 중립적인 프롬프트를 사용하고 개인적인 대화는 붙여 넣지 마세요.
  공유 전에는 `mblab validate`를 실행하세요.
  계획이 없거나 실행 ID가 미등록이어도 읽을 수 있는 수집·채점 기록을 검사합니다. 검사 대상은
  기록한 프롬프트와 응답, 모델 표시명과 위치, 생각 시간 표시 문구, 기록자 ID, 메모,
  프로토콜 이탈 사유, 채점자 ID와 채점 메모입니다. API의 거부·오류 문구를 포함해
  API가 반환한 문자열과 `api-unrecorded.jsonl`의 최상위 문자열 필드도 검사합니다.
  검증 메시지에서는 감지한 이메일 주소,
  전화번호, 카드 번호, API 키 등을 가립니다. 공유할 때는 원본 파일과 생성된 보고서도 직접 확인하세요.
- UI 실험에는 API 키가 필요 없습니다. 공식 API 실험은 키를 `OPENAI_API_KEY`에서만 읽어
  공식 SDK에 넘기고, 출력하거나 디스크에 쓰지 않습니다. 오류 메시지에서도 키를 지웁니다.
  요청은 `store=false`로 보냅니다.

## 알려진 한계

- 표시된 라벨은 클라이언트가 보여 준 것이지 서버 측 기록이 아닙니다.
- 행동 지표(정확도, 시간, 생각 중 표시)는 모델 선택이 아닌 이유로도 달라질 수 있습니다:
  서버 부하, 서버 측 실험, 사용량 한도, 앱 업데이트.
- 스톱워치 시간에는 반응 시간·네트워크·렌더링 시간이 포함되며(대략 ±1초), API 지연 시간과
  비교할 수 없습니다.
- 조건당 18개 응답으로는 큰 차이만 드러납니다. 구간은 독립성을 가정하며 6개 문제를 넘어
  일반화되지 않습니다.
- 계정 하나, 기기 하나, 기간 하나. 서비스는 예고 없이 바뀔 수 있어 결과가 다음 주에도
  유지된다는 보장이 없습니다.
- 실험자는 자신이 맞춘 조건을 모를 수 없습니다. 채점은 자동이고 수동 채점은 블라인드
  채점지를 쓰지만, 응답 스타일이 조건을 암시할 수 있습니다.
- UI 실험과 공식 API 측정은 서로 다른 영역입니다. 한 실험은 한 실행 방식만 쓰고, 다른
  방식의 기록은 거부하며, 결과는 나란히 비교할 뿐 합치지 않습니다.
- API가 알려 준 값(모델 id, 토큰 수, 되돌려 준 추론 수준)은 제공사의 수치이며 독립적으로
  검증되지 않습니다. 추론 수준 설정이 내부에서 어떻게 적용되는지는 관측할 수 없습니다.

## 기여

버그 제보, 문제 제안, 문서 수정, 독립적인 재현 실험을 환영합니다 —
[CONTRIBUTING.md](../CONTRIBUTING.md)(영문)를 참고하세요. 결과를 공유할 때는 개인정보 점검
후 실험 디렉터리 전체를 공유해 주세요. 보고서의 *Reproduction* 절에 보고서를 만든 코드의
커밋이 적혀 있고, `mblab report --check`는 아무 파일도 쓰지 않고 보고서를 다시 만들어
비교합니다. *Result submission* 이슈 템플릿에 포함할 항목이 있습니다.

`--check`로 비교하려면 저장된 보고서가 유효한 UTF-8이어야 합니다. 파일이 손상됐다면
`mblab report -s STUDY --out recovered.md`로 새 사본을 만들고 원본을 보존할 수 있습니다.

전송 전에 `mblab manifest -s original-study --out inputs.json`을 실행하면 정의, 계획,
실행 기록, 채점 기록, 보류된 API 응답 기록의 원본 바이트에 대한 해시가 저장됩니다.
수신자는 `mblab manifest -s received-study --check inputs.json`으로 사본을 확인할 수
있습니다. 선택 파일의 누락과 빈 파일도 구별합니다. 종료 코드는 일치하면 0, 차이가 있으면
1, 명세가 잘못되었거나 파일을 읽을 수 없으면 2입니다. 수집자의 신원과 관측 경위는 별도의
근거로 확인해야 합니다.

벤치마크를 전달할 때는 `mblab benchmark manifest DIR --out inputs.json`으로
`benchmark.yaml`과 `runs.jsonl`의 해시를 저장하세요. 받은 쪽은
`mblab benchmark manifest RECEIVED_DIR --check inputs.json`으로 두 파일의 바이트가
일치하는지 확인할 수 있습니다. 생성된 Markdown 보고서도 확인하려면
`mblab benchmark report RECEIVED_DIR --check`를 실행하세요.

## 로드맵

- [x] 공식 API 실행기(한 모델의 추론 수준별 비교, OpenAI Responses API) — 별도 실행
  방식, `mblab run-api`
- [x] 독립적으로 계산한 정답과 사람이 기록한 실행으로 이루어진 벤치마크 — `mblab benchmark`
  (Benchmark 01, 예비 결과)
- [x] 수동 채점의 평가자 간 일치도 — `mblab grade agreement`
- [x] 사용자 요금표를 적용한 추론 수준별 비용 비교(API) — `mblab cost`
- [x] iOS·Android·웹의 수동 UI 실험 간 비교 — `mblab compare`
- [x] 여러 수동 UI 실험의 조건별 비율 분포 — `mblab replications`
- [x] 수동 UI 실험 하나의 클라이언트 버전별 기술통계 추이 — `mblab trend`
- [x] 등록된 조건 하나의 정답률 변화점 탐색 — `mblab change-point`
- [x] 두 템플릿에서 쓰는 로컬 JSON 문제 묶음 — `mblab tasks export`, `mblab init --task-pack`
- [x] 설치한 데이터셋 플러그인을 실행해 벤치마크 과제를 JSON 문제 묶음으로 저장 — `mblab tasks build`
- [x] API가 반환한 모델 ID별 기술통계 — `mblab api-trend`

아직 구현되지 않았습니다. 데이터 모델이 실행 방식을 구분하고 있어 UI 실험을 바꾸지 않고
추가할 수 있습니다.

- [ ] Anthropic, Google API 실행기
- [ ] 독립적 수집 이력 검증과 GitHub Pages 보고서 공개

## 라이선스

[MIT](../LICENSE)
