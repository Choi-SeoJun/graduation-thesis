# 국내 주식 매수·매도 타이밍 연구

**졸업논문**　최서준, 「국내 주식 매매 타이밍에 대한 지도학습과 강화학습 비교」. 삼성전자·SK하이닉스·NAVER의 예측 확률이 실제 매수·매도와 거래비용 차감 후 수익으로 어떻게 이어졌는지 비교했다. [한글 원본](./논문/국내%20주식%20매매%20타이밍%20연구.hwp) · [PDF](./논문/국내%20주식%20매매%20타이밍%20연구.pdf) · [본문과 참고문헌 읽기](./논문/논문%20원고.md)

**연구 질문**　어제까지의 정보로 오늘 시가에 사고파는 시스템이 세 종목 각각에서 단순 전략보다 비용 차감 후 성과가 좋은가? 기업 계약 보도를 더 빨리 또는 더 많이 확보하면 매수·매도일과 수익·낙폭이 얼마나 달라지는가? 로지스틱 회귀를 주 모델로 고정하고 랜덤포레스트로 같은 비교를 반복한다.

[연구 설계와 기준을 정한 근거](./졸업논문%20연구설계.md) · [종목 선정 근거](./졸업논문%20연구설계.md#연구-대상-종목) · [선행연구 14편의 방법과 한계](./선행연구%20검토.md) · [설계 변경 기록](https://github.com/Choi-SeoJun/graduation-thesis/commits/main/)

## 추가 검증 결과

논문 Ⅳ장 6~11절에 사후 검증을 추가했다. 2022~2024년은 매년 독립 평가했고 2025년은 연간, 2026년은 1~3분기 연속 계좌다. 기존 5거래일 전망과 55% 매수·45% 매도 규칙을 주 분석으로 유지했다.

| 분석 | 확인한 결과 | 자료 |
| --- | --- | --- |
| 매매 문턱 5쌍 | 2025년 SK하이닉스 로지스틱의 다매체 계약 보도 추가 효과가 −43.62~+29.67%p로 달라졌다. | [170개 계좌와 매도일](research/robust_thresholds.csv) |
| 직전 60거래일 코스피 추세 | ±5% 기준 2025년 상승 추세 164일에 세 종목 모두 로지스틱 일평균 수익률이 단순 보유보다 낮았다. 하락 추세는 6일뿐이었다. | [종목별 국면과 일평균 수익률](research/robust_regimes.csv) |
| 날짜를 맞춘 원형 블록 부트스트랩 | 2025년과 2026년의 18개 비교 중 95% 구간 전체가 양수인 경우는 5·10·20일 블록에서 모두 없었다. | [구간 135개](research/robust_bootstrap.csv) |
| FQI 시드 30개 | 2026년 NAVER의 보유 대비 성과는 15회 우위, 2회 동률, 13회 열위였다. | [450개 계좌](research/robust_seeds.csv) · [분포와 승률](research/robust_seeds_summary.csv) · [상자그림](논문/그림/강화학습-시드분포.png) |
| 위험조정 성과 | 2026년 1~3분기 FQI가 매수 후 보유를 앞선 종목은 샤프 2개, 소르티노 3개, 칼마 1개였다. 2025년에는 세 지표 모두 0개였다. | [전략별](research/risk_adjusted.csv) · [FQI 시드별](research/risk_adjusted_fqi.csv) |
| 지도학습 판단 근거 | 14개 계좌의 3,028개 예측과 주문을 대조했다. SK하이닉스 두 모형은 당일 계약 입력이 모두 0이었으나 45% 매도선 양쪽으로 갈렸다. | [일별 분해](research/decision_explanations.csv) · [변수별 요약](research/decision_explanations_summary.csv) · [회귀계수](research/decision_explanations_coefficients.csv) · [재현 확인](research/decision_explanations_audit.csv) |
| 강화학습 판단 근거 | Windows 30개 계좌에서 강제 청산을 제외한 636건의 체결을 분석했다. 가장 크게 작용한 변수는 삼성전자 5일 수익률, SK하이닉스 이평선 괴리율, NAVER 코스피 수익률이었다. | [행동가치 차이](research/fqi_explanations.csv) · [변수별 요약](research/fqi_explanations_summary.csv) · [재현 확인](research/fqi_explanations_audit.csv) |
| 환경별 재현성 | Ubuntu와 Windows 75쌍 중 52쌍에서 행동가치가 달랐고 32쌍에서 주문과 수익률이 달랐다. | [최초 불일치](research/fqi_divergence.csv) · [로그 계산 변경](research/fqi_divergence_log.csv) · [보상 한 건씩 변경](research/fqi_divergence_single.csv) · [반복별 분기](research/fqi_divergence_trace.csv) |

국면별 수익률과 부트스트랩은 원래 Ubuntu FQI 5개 시드의 검증된 일별 장부를 썼다. 국면은 주문 전날까지의 코스피 수익률로 구분하고 ±3·5·7%에서 각각 집계했다. 부트스트랩은 연도와 블록 길이별로 10,000회씩 날짜를 공통 추출했다. 시드별 복리수익률을 구한 뒤 중앙값과 매수 후 보유의 차이를 계산했다. 구간은 적합된 정책의 실현 경로에 조건부이며 다중비교 보정은 적용하지 않았다.

추가 학습은 Windows에서 기존 11·23·37·53·71과 101~125를 모두 실행했다. 기존 Ubuntu와 동일한 시드 75개 중 수익률이 달라진 경우는 개발기 17개, 2025년 6개, 2026년 9개였다. 이전 Windows 개발 계좌 45개의 수익률·낙폭·체결 수는 모두 재현됐다. [기존 시드 대조표](research/robust_seeds_comparison.csv)

### 표 13~17을 읽는 법

- **위험조정 성과**는 최초 자금부터 청산일까지 현금 보유일도 포함한다. 무위험·목표 수익률은 0, 연환산은 252거래일 기준이다. 샤프 분모는 일별 표본표준편차, 소르티노 분모는 음수만 남기고 양수를 0으로 바꾼 전체 일별 수익률의 제곱평균제곱근이다. 칼마는 연환산 복리수익률을 기간 최대낙폭으로 나눴다. 원래 Ubuntu 다섯 계좌에서 각 지표의 중앙값을 따로 구했다. 2023년 삼성전자·SK하이닉스의 시드 23은 현금만 보유해 분모가 0인 지표와 해당 중앙값을 비웠다. 연환산 값은 관측 구간의 비교용이다.
- **기여도**는 로지스틱의 로그오즈, 랜덤포레스트의 상승 확률, FQI의 주식 가치와 현금 가치 차이로 단위가 다르다. [나무 모형의 SHAP 계산](src/tree_attribution.py)은 분기별 학습 가중치를 이용한다. CSV는 원단위이며 표 15의 RF는 100배, FQI와 표 17은 10,000배다. 지도학습 시장 조건의 [왕복 거래](research/decision_explanations_trades.csv) 43건은 이익 23건, 손실 20건이다. [손익별 매수 기여도](research/decision_explanations_outcomes.csv)는 비용을 차감하고 배당은 제외했으며 기말 청산 6건을 포함한다. 모형이 어떤 신호를 냈는지 설명하는 수치로, 수익에 대한 인과효과를 나타내지 않는다.
- **계산 민감도**는 Windows에서 같은 자산비율에 자연로그를 적용하는 연산만 바꿨다. 기존 계산으로 75개 Windows 계좌의 행동가치를 모두 재현했다. 십진 유효숫자 28자리로 로그를 구해 다시 부동소수점으로 변환하자 수익률이 Ubuntu와 일치한 경우가 43쌍에서 61쌍으로 늘었다. 기존 불일치 22쌍이 일치하고 기존 일치 4쌍은 달라졌다. 2026년 NAVER 시드 23에서는 보상 네 건의 차이가 세 번째 반복부터 분기에 영향을 주었다. `decimal_case`는 이 사례의 Ubuntu 행동가치 364개를 재현한 Windows 진단 실행이며 표 15와 주 분석에는 포함하지 않았다. 서버의 원래 중간 연산 기록이 없어 환경별 차이 전체를 이 원인으로 확정할 수 없다.

### 추가 검증 재현

학습에는 Python 3.11.15, scikit-learn 1.7.2, NumPy 2.4.6, SciPy 1.17.1을 사용했다. 그림 생성에는 Matplotlib가 필요하다. 공개 CSV에서 그림만 다시 그리려면 `python -m src.robust_seeds --plot-only`를 사용한다. 아래 전체 검증에는 기존 개발·시험·2026년 시세와 입력 자료, 예측 확률 및 일별 원장을 로컬에 복원해야 한다. 원장 경로와 공개 해시 확인 절차는 [부트스트랩 코드](src/robust_bootstrap.py)에 있다.

```sh
python -m src.robust_thresholds
python -m src.robust_regimes
python -m src.robust_bootstrap
python -m src.robust_seeds --train --workers 8
python -m src.robust_seeds --verify-windows
python -m src.risk_adjusted
python -m src.explain_decisions
python -m src.fqi_divergence --workers 4
python -m src.explain_fqi --workers 3
```

`--verify-windows`는 Windows 실행 결과를 Git 이력의 이전 개발 계좌와 대조한다. `14c7923` 커밋이 포함된 저장소가 필요하다. 마지막 두 명령은 Windows 추가 학습 원장과 같은 수치 연산 환경을 전제로 한다. 일치하지 않는 재학습 결과를 기존 계좌의 판단으로 해석하지 않도록 원장의 행동가치와 다르면 중단한다.

## 무엇을 비교하나

[2026년 1~3분기 지도학습 모의운용](docs/forward-2026-results.md) · [같은 기간의 강화학습 모의운용](docs/forward-2026-fqi-results.md) · [강화학습 개발 결과](docs/fqi-development-results.md)

**주 비교는 분기 실적을 이투데이로 고정하고 계약 뉴스의 출처만 바꾼 두 계좌다.** 각 종목에서 같은 거래일·모델·비용으로 매수일과 매도일, 거래비용 차감 후 수익률, 최대낙폭의 차이를 계산한다. 같은 계약의 후속 보도는 한 사건으로 묶고, 여러 매체에서 확인되면 먼저 이용할 수 있었던 거래일에 한 번만 반영한다.

| 서버 조건 | 계약 뉴스 | 분기 실적 |
|---|---|---|
| `contracts-earnings` · 주 비교 | 이투데이 | 이투데이 |
| `union-contracts-earnings` · 주 비교 | 이투데이 + 빅카인즈 수록 타 매체 | 이투데이 |
| `contracts` | 이투데이 | 사용하지 않음 |
| `union-contracts` | 이투데이 + 빅카인즈 수록 타 매체 | 사용하지 않음 |
| `market` | 사용하지 않음 | 사용하지 않음 |

다섯 조건 모두 같은 가격·거래량·시장 입력을 사용한다. **삼성전자(`005930`), SK하이닉스(`000660`), NAVER(`035420`)**를 각각 자기 과거 자료로 학습하고 다음 기간에 검증한다. 로지스틱 회귀와 랜덤포레스트가 추세·변동성·상대거래량 등의 지표와 조건별 뉴스를 보고, 다음 거래일 시가부터 5거래일 뒤 시가가 더 높을 가능성을 추정한다. 현금 보유 중 점수 0.55 이상이면 매수하고, 주식 보유 중 0.45 이하면 매도한다. 두 문턱 사이에서는 보유 상태를 유지한다. 매일 종가에 판단하고 다음 거래일 시가에 주문을 집행한다. 현금 유지·매수 후 보유·20일 이동평균 매매와 동일한 비용 기준으로 비교한다. [모델·거래 규칙](./졸업논문%20연구설계.md) · [계약 뉴스 출처별 대조](docs/bigkinds-audit.md)

## 어느 기간으로 검증하나

| 기간 | 쓰임 |
|---|---|
| 2019년 12월 30일 | 당시 코스피 보통주 시가총액 상위 3종목으로 표본 확정 |
| 2020~2024년 | 2020~2021년부터 학습을 시작해 2022년, 2023년, 2024년을 차례로 검증. 매번 검증 연도보다 앞선 자료로만 학습 |
| 2025년 | 2020~2024년 자료로 학습한 뒤 고정된 5거래일 예측·매매 규칙으로 242거래일 최종 평가 완료 |
| 2026년 1~3분기 | 2025년 말까지 확정된 방향 정답으로 지도학습을, 같은 시점까지의 거래 경험으로 강화학습을 각각 다시 학습했다. 두 방식을 같은 182거래일의 연속 모의계좌로 비교했다. |

## 현재 결과

2026년 9개월 모의운용에서 뉴스 없는 로지스틱 회귀의 매수 후 보유 대비 성과는 삼성전자 +1.33%p, SK하이닉스 −33.12%p, NAVER −8.43%p였다. 세 종목에서 시장 변수, 이투데이 계약, 이투데이 계약·실적을 같은 날짜에 비교했다. 각 종목의 방향 정확도, 균형정확도, 분기별 순수익률, 최대낙폭과 체결 횟수를 공개한다. 빅카인즈를 추가한 2026년 두 조건은 원본 미확보로 미측정이다. [종목·모델·조건별 표](docs/forward-2026-results.md)

같은 9개월의 뉴스 없는 강화학습 수익률 중앙값은 삼성전자 +56.56%, SK하이닉스 +148.31%, NAVER −6.02%였다. 매수 후 보유와 비교하면 각각 −71.46%p, −22.01%p, +13.10%p였고, 세 종목 모두 최대낙폭 중앙값이 더 작았다. 시장 변수 정책 15개 중 11개가 보유 구간의 길이를 맞춘 무작위 일정의 수익률 중앙값을 넘었다. [2026년 강화학습 결과와 일별 계좌 그림](docs/forward-2026-fqi-results.md) · [결과 산출 전에 고정한 기준](docs/forward-2026-fqi-protocol.md)

2022~2024년 강화학습은 매일 다음 시가의 목표 보유 상태를 선택했다. 같은 Ubuntu 서버에서 두 번 독립적으로 학습한 결과, 연구 파일 561개와 225개 계좌의 일별 기록 총 55,125행이 바이트 단위로 일치했다. Windows에서 별도로 학습했을 때는 225개 중 77개의 연간 수익률이 달라졌다. 뉴스 없는 정책 45개는 보유 기간을 맞춘 90,000개 일정과 비교했다. [강화학습 개발 결과](docs/fqi-development-results.md) · [Ubuntu 재학습 검증 기록](research/fqi_ubuntu_repeat.json) · [시드별 거래·수익·위험](research/development_fqi.csv)

2025년에는 2020~2024년 자료로 학습한 강화학습 정책을 고정하고, 지도학습 성과를 이미 확인한 기간에 75개 모의계좌를 평가했다. 뉴스 없는 강화학습의 시드별 수익률 중앙값은 삼성전자 +49.82%, SK하이닉스 +149.51%, NAVER +6.55%로 세 종목 모두 로지스틱 회귀를 웃돌고 매수 후 보유를 밑돌았다. 보유 기간을 유지하면서 매매 날짜를 바꿀 수 있던 13개 정책 중 10개가 무작위 일정의 수익률 중앙값을 넘었다. [후향 평가 기준](docs/holdout-2025-fqi-protocol.md) · [2025년 강화학습 결과](docs/holdout-2025-fqi-results.md)

[보유 기간을 맞춘 타이밍 검증](docs/timing-benchmark.md)에서 시장 변수 로지스틱 회귀가 무작위 비교 계좌의 순수익률 중앙값을 넘은 경우는 9개 중 4개였다. [2025년 SK하이닉스 거래 사례](docs/holdout-hynix-case.md)에서는 계약 뉴스 출처를 늘린 계좌가 방향을 2건 더 맞히고도 수익률이 9.83%p 낮아진 과정을 체결일과 보유 수량으로 설명한다.

[세 종목의 예측 기간·모델·뉴스 조건별 방향 적중률과 연도별 상세 표](docs/forecast-accuracy.md)

[그래디언트 부스팅 추가 개발 검증](docs/development-boosting.md)에서는 2022~2024년 세 종목과 다섯 뉴스 조건에서 로지스틱 회귀 및 랜덤포레스트와 확률 예측·비용 차감 후 매매 성과를 비교했다.

2025년 최종 시험에서 시장 변수 로지스틱 회귀는 매수 후 보유보다 삼성전자 85.94%p, SK하이닉스 172.91%p, NAVER 47.52%p 낮았다. 랜덤포레스트는 NAVER에서 보유보다 2.73%p 높았다. 이투데이 분기 실적을 고정하고 계약 뉴스의 출처를 늘리자 로지스틱 회귀의 순수익률은 삼성전자 −1.01%p, SK하이닉스 −9.83%p, NAVER +3.46%p 달라졌다. 실제 체결은 각각 4일, 6일, 6일 바뀌었다. [2025년 결과와 개발 기간 비교](docs/holdout-2025-results.md) · [30개 계좌](research/holdout_validation.csv) · [출처별 체결 변경과 예측 확률](research/holdout_execution_changes.csv) · [최종 시험 사전 기록](docs/holdout-2025-protocol.md)

2022~2024년 세 종목의 서버 지도학습 검증을 완료했다. 5거래일 시장 변수 로지스틱 회귀 계좌는 9개 종목·연도 중 5개에서 매수 후 보유보다 손실이 작았고, 2023년에는 세 종목 모두 매수 후 보유 수익률을 밑돌았다. 분기 실적을 고정하고 계약 매체를 넓힌 비교에서는 2개에서 수익률이 높아졌고 5개에서 낮아졌으며 2개는 같았다. [검증 결과와 그림](docs/development-validation.md) · [기본 90개 계좌](research/development_validation.csv) · [매체별 주문 변경](research/development_source_contrasts.csv) · [예측 기간·비용·변수 보조 검증](research/development_sensitivity.csv)

각 종목의 2020~2024년 거래일 **1,231일**에 시장 입력과 출처별 계약 사건, 이투데이 분기 발표 20건을 연결했다. 각 사건의 첫 가용 시각과 종가 판단일을 추적할 수 있다. 아래 자료는 학습 전 입력 점검 결과다. [종목·연도별 집계](docs/pretraining.md) · [사건별 근거](research/contract_source_events.psv) · [계약 뉴스 일별 입력](research/contract_source_daily.csv) · [분기 실적·자료 공백 일별 입력](research/etoday_daily_context.csv)

쌍바닥·쌍봉 규칙은 개발 종가에서 같은 종류의 연속 극점 978쌍, 간격 충족 10쌍, 가격과 목선 조건 충족 2쌍, 최종 돌파 0일이었다. 이 도형을 매매 신호로 쓰기에는 관측 사례가 없어 본실험에서 제외했다. 재현 명령은 개발 시세 복원 후 `python -m research.chart_pattern_screen`이다. [연도별 결과](research/chart_pattern_counts.psv) · [종목별 단계 집계](research/chart_pattern_funnel.psv)

## 서버에서 시작하기

새 서버에서는 Python 3.11을 사용한다. 프로젝트를 내려받고 가상환경을 만든 뒤 다음 명령으로 개발 자료를 복원한다. 준비 명령은 시세를 내려받고 입력 파일 해시를 확인한다. 뉴스 판정과 분기 실적은 저장소에 있어 회원 로그인이나 기사 재수집이 필요하지 않다.

```sh
git clone https://github.com/Choi-SeoJun/graduation-thesis.git
cd graduation-thesis
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-server.txt
python -m src.server_setup
python -m src.server_train
```

입력을 점검한 뒤 다음 명령으로 **세 종목의 지도학습**을 실행한다. 종목마다 로지스틱 회귀와 랜덤포레스트를 다섯 입력 조건에서 각각 학습하고 2022·2023·2024년을 차례로 검증한다. 강화학습은 `python -m src.server_train --train --method fqi`로 재현한다.

```sh
python -m src.server_train --train
```

종목별로 실행할 때는 다음 중 원하는 줄을 쓴다. 각 종목의 결과는 별도 디렉터리에 저장된다.

```sh
python -m src.server_train --train --symbol 005930
python -m src.server_train --train --symbol 000660
python -m src.server_train --train --symbol 035420
```

시세 재다운로드 없이 시작하려면 연구자용 `data/local/server-handoff.zip`을 서버의 **빈 디렉터리**에 푼다. 세 종목의 준비된 입력과 실행 코드가 들어 있다. 그 디렉터리에서 Python 3.11 환경에 같은 패키지를 설치한 뒤 아래 명령을 실행한다.

```sh
python -m src.server_setup --verify-only
python -m src.server_train --train
```

기본 결과는 `data/local/server-runs/contract-sources-v1/paired-observed/h5/<종목코드>/<검증연도>/source-comparison/`에 저장된다. `supervised.csv`에 지도학습 후보별 결과가 담긴다. 강화학습의 출처 비교는 `data/local/server-runs/contract-sources-v1/fqi-daily/paired-observed/<종목코드>/<검증연도>/source-comparison/`에 저장한다. 이 경로의 `fqi.csv`에는 시드별 결과, `fqi-seeds.csv`에는 같은 시드 쌍에서 구한 차이의 중앙값과 범위가 저장된다. **주 비교는 `contrast=with-earnings`를 읽는다.** `net_return_delta_pp`가 양수이면 다매체 조건의 비용 차감 후 수익률이 높았고, `drawdown_delta_pp`가 양수이면 다매체 계좌의 최대낙폭이 더 컸다. `with-earnings/<모델>/daily.csv`에서 판단일과 체결일, 목표 보유 상태, 주문 방향·수량을 확인할 수 있다. 연말 강제청산은 별도 표시한다.

각 검증연도의 `<입력 조건>/<모델>/forecast-diagnostics.json`에서 예측일 수, 정확도·균형정확도와 Brier 점수를 확인한다. 정확도는 훈련 다수 클래스, Brier는 훈련 상승 비율을 사용한 단순 예측과 비교한다. 종목별 `selected.json`은 세 개발 검증연도의 운용 후보 선정 결과다. 논문의 주 분석은 세 종목 모두 사전 지정한 로지스틱 회귀 결과를 보고한다.

종목·연도 일부를 검증하려면 `--symbol 005930 --year 2022`를 추가한다. `--method supervised --horizon 1` 또는 `--horizon 10`은 지도학습의 목표 기간을 바꾸는 보조 실험이다. `--features`는 시장 변수 묶음, `--complete-news-only`는 이투데이 자료 공백일을 제외한 사후 비교, `--slippage-sensitivity`는 같은 점수에 편도 슬리피지 0·5·10bp를 적용한다. `--price-only`는 시장 입력으로만 실행한다. [변수 정의와 표본](docs/data-notes.md)

## 로컬에서 개발 자료 다시 만들기

프로젝트 루트에서 순서대로 실행한다. 이투데이의 일별·월별 목록은 로컬에 캐시된다. 원자료의 제공처가 과거 값을 갱신할 수 있으므로 동일 시점 결과를 재현할 때는 보관한 서버용 묶음과 해시를 사용한다.

```sh
python -m src.fetch_market
python -m src.exchange_archive
python -m src.market_data
python -m src.news_archive
python -m src.contract_review collect
python -m src.contract_review queue
python -m src.contract_review finish
python -m src.earnings
python -m src.news_events
python -m src.contract_sources
python -m src.prepare
python -m src.baselines
python -m unittest discover -s tests
python -m pip install matplotlib==3.10.8
python -m src.report
python -m src.bundle
```

GitHub에는 연구자가 판정한 사건·거래일별 뉴스 입력, 실행 코드와 파일 해시를 기록한다. 시세 원본, 회원 엑셀, 기사 본문과 모의계좌 거래원장은 로컬의 `data/local/`에 보관한다.
