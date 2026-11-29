# auto-trader — 제로 상태 자기학습 코인 자동매매

BTC/USDT·ETH/USDT 무기한선물을 **스스로 학습해서** 매매하는 시스템입니다.
레버리지, 손절, 익절, 트레일, 보유기간, 일자청산 여부, 타임프레임을 사람이 정해두지 않고,
`auto_train.py` 가 2년 실제 데이터의 학습구간 안에서 매번 새로 고릅니다.

> **먼저 읽을 것 — 현재 판정은 `CASH_OBSERVE` 입니다.**
> 2년 워크포워드 OOS에서 어떤 학습 정책도 승격 게이트(t≥1.8, PF≥1.15, MDD≤25%,
> 플러스 폴드≥55%, 거래≥50)를 통과하지 못했습니다.
> 그래서 봇은 **신규 진입 없이 현금 보유**가 기본 동작입니다. 이건 실패가 아니라
> "비용을 넘는 엣지가 없다"는 검증 결과이고, 시스템은 게이트를 통과할 때까지 스스로 켜지지 않습니다.
> 자세한 수치는 `outputs/auto_train_report.md` 참고.

---

## 1. 무엇을 학습하나 (사람이 정한 규칙 없음)

| 구성 | 내용 |
|---|---|
| 입력 | 시장 상태의 원시 표현 29개: 멀티호라이즌 수익률(1~96봉), 실현변동성, ATR, 거래량/테이커비율, 펀딩(현재·3일·z), 공포탐욕, 미결제약정 변화, 롱숏비, 시간 |
| 방향/플랫 | GradientBoosting 회귀모델이 예측한 **ATR 단위 기대수익** |
| 진입 임계값 | 0 ~ 1.0 ATR (학습) |
| 예측 부호 | 그대로(+1) / 뒤집기(−1) — 시장이 모멘텀인지 되돌림인지도 학습 |
| 레버리지 | 1x·2x·3x·5x·7x·10x (격리마진 청산 물리로 평가) |
| 손절 | 없음 / ATR 1·2·3·4배 / 1·2·3·5·8% |
| 익절 | 없음 / ATR 2·3·4·6배 / 2·4·6·10% |
| 트레일 | 없음 / ATR 1.5·2·3·5배 |
| 보유기간 | 15m 8~288봉, 1h 6~168봉, 4h 3~60봉, 1d 3~30봉 (멀티데이 스윙 포함) |
| 청산 규칙 | 일자청산 여부, 신호반전 청산 여부 (학습) |
| 타임프레임 | 15m · 1h · 4h · 1d |

`EMA 교차`, `RSI`, `돌파` 같은 사람이 만든 규칙은 **모델 입력도, 고정 규칙도 아닙니다.**

## 2. 검증 방식 (워크포워드, 미래 참조 0)

```
데이터 시작 ── 학습(확장) ── 검증(뒤 30% 또는 --val-days N일) ── OOS 30일 ──▶ 30일 전진
```
- 학습은 데이터 시작부터 **앵커드 확장**(최소 90일 → 30일씩 증가).
- 폴드마다: 모델 학습(검증창 앞부분, 라벨 지평만큼 purge) → 검증창에서 정책 후보 탐색
  → **다음 30일 OOS**에 선택된 정책 하나만 적용.
- 검증창 길이는 기본이 학습구간의 뒤 30%입니다. `--val-days 60` 처럼 주면 **학습구간 마지막 봉에서
  뒤로 정확히 그 달력일 수**가 검증창이 됩니다(폴드·OOS 구간은 그대로라 30일/60일 검증창을 같은 OOS에서 비교할 수 있음).
- OOS 구간은 모델 학습에도, 정책 선택에도 쓰이지 않습니다.
- 라벨(미래수익)은 학습구간 안에서만, 경계에서 horizon 만큼 잘라냅니다.

### 체결·비용·청산 물리
- 진입: 봉 종가 신호 → **다음 봉 시가**, maker 2bp + 슬리피지 1bp
- 청산: 손절/트레일 taker 5bp, 익절·시간·반전·일자청산 maker 2bp, 모두 슬리피지 1bp
- 펀딩: 보유 중 00/08/16 UTC 정산을 실제 정산레이트로 손익 반영
- **격리마진**: 명목가 = 자본 × 학습된 레버리지, 청산가 = 진입가×(1∓(1/L − 0.5%)).
  봉 고저가 청산가를 건드리면 마진 전액 손실로 청산.

## 3. 승격 게이트 (유일한 고정 판정 기준)

| 항목 | 기준 |
|---|---|
| t값 (거래당 자본수익률) | ≥ 1.8 |
| Profit Factor | ≥ 1.15 |
| Max Drawdown | ≤ 25% |
| 플러스 OOS 폴드 비율 | ≥ 55% |
| 거래 수 | ≥ 50 |

하나라도 못 넘으면 `models/active_model.json` 의 `status` 가 `CASH_OBSERVE` 가 되고
봇은 신규 진입을 하지 않습니다. 통과한 심볼만 `models` 에 실립니다.

## 4. 실행

```bash
pip install -r requirements.txt          # ccxt 는 실거래 때만 필요

python3 data.py                          # 실제 데이터 내려받기(캐시)
python3 auto_train.py                    # 2년 워크포워드 학습·검증 + 게이트 판정 (~2분/심볼)
python3 auto_train.py --val-days 60      # 검증창을 60일로 고정 (30일 대비 실험)
python3 auto_train.py --quick            # 최근 3폴드만 빠르게 점검

python3 paper_sim.py --days 120          # 실제 과거 차트로 $10,000 페이퍼 재생
python3 paper_sim.py --live              # Bitget 실시간 캔들로 재생

python3 bot.py --dry-run                 # 설정·모델·거래소·리스크 점검 (주문 없음)
python3 bot.py --paper-once              # 실시간 시세로 1회 판단 (페이퍼)
python3 bot.py --paper-once --shadow     # 미승격 후보정책 그림자 실행 (실주문 없음)
python3 bot.py --loop                    # 24/7
python3 dashboard.py                     # 웹 대시보드 http://127.0.0.1:8080
```

### 산출물
| 파일 | 내용 |
|---|---|
| `models/active_model.json` | 판정 + 학습된 정책(레버리지·손절·익절·보유·타임프레임) + 모델 경로 |
| `outputs/auto_train_report.md` | 폴드별 정책·성과, 게이트 사유, USD 손익 |
| `outputs/equity_curve.png` | OOS 자본곡선($10,000) + 포트폴리오 |
| `outputs/chart_trades.png` | 실제 가격 차트 위 진입/청산 마커 + 자본곡선 |
| `outputs/paper_sim.png`, `paper_sim_trades.csv` | 실제 봉 페이퍼 재생 체결 로그·차트 |
| `outputs/val_window_comparison.md` | 검증창 30일·60일·대조군·이전 실행 비교 (같은 OOS에서) |
| `outputs/auto_train_report_prev_frac30.md` | 이전 실행(검증창 = 학습구간 뒤 30% 비율) 원본 리포트 사본 |
| `logs/trades.csv` | 봇이 실제로 낸(또는 흉내낸) 주문·체결 로그 |

## 5. 24/7 운영

### 개인 PC (Linux/mac)
```bash
nohup python3 bot.py --loop --auto-retrain >> logs/bot_stdout.log 2>&1 &
```

### VPS (권장: 도쿄/싱가포르, 핑 20ms 이하)
```bash
sudo apt update && sudo apt install -y python3-venv
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env && nano .env        # MODE=paper 로 먼저
python3 bot.py --dry-run
python3 bot.py --loop --auto-retrain
```

systemd 예시 (`/etc/systemd/system/auto-trader.service`):
```ini
[Unit]
Description=auto-trader bot
After=network-online.target

[Service]
WorkingDirectory=/home/USER/auto-trader
EnvironmentFile=/home/USER/auto-trader/.env
ExecStart=/home/USER/auto-trader/.venv/bin/python bot.py --loop --auto-retrain
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
```

### 운영 순서 (반드시)
1. `MODE=paper` 로 2~4주 → `logs/trades.csv` 와 `outputs/paper_sim.png` 비교
2. `MODE=live` + API 키 (출금 권한 없는 키, IP 화이트리스트)
3. 계좌 비상 브레이크를 켜고 싶으면 `.env` 의 `EMERGENCY_MAX_DD_PCT` 만 설정
   (전략의 레버리지·손절은 건드리지 않음)

## 6. LLM 어드바이저 (선택, 무료 티어)

`llm_advisor.py` 는 무료 LLM 을 **판단 보조**로만 붙입니다. 하는 일은 두 가지뿐입니다.

1. **레짐/뉴스 리스크 거부권** — 진입 직전 시장 상태(수익률·변동성·펀딩·F&G·OI)를 요약해
   "지금 진입은 위험"이라는 판단이 나오면 그 진입만 건너뜁니다. 포지션 크기·레버리지·손절·익절은
   절대 바꾸지 않고, 호출 실패·키 없음이면 **fail-open**(그냥 진행)입니다.
2. **트레이드 저널** — 청산 때 왜 그랬는지 2문장 설명을 `logs/trade_journal.md` 에 남깁니다.

```bash
# .env
LLM_ADVISOR=1
GROQ_API_KEY=gsk_...        # 또는 GEMINI_API_KEY / OPENROUTER_API_KEY
```

### 무료 키 받기
| 제공자 | 발급 | 비고 |
|---|---|---|
| Groq | https://console.groq.com/keys | 가입 후 Create API Key. 기본 `openai/gpt-oss-120b`, 대안 `qwen/qwen3.8-27b` |
| Google Gemini | https://aistudio.google.com/apikey | "API 키 만들기" → `GEMINI_API_KEY`. Flash-Lite 무료 티어 |
| OpenRouter | https://openrouter.ai/keys | 모델명 뒤 `:free` 인 모델만 사용 |

```bash
python3 llm_advisor.py --status     # 켜짐/꺼짐 확인
python3 llm_advisor.py --check BTCUSDT
```

백테스트(`auto_train.py`, `paper_sim.py`)는 LLM 을 호출하지 않습니다. 과거 검증은 100% 로컬 계산입니다.

## 7. 안전장치

- **CASH_OBSERVE**: 게이트 미통과면 어떤 경우에도 신규 진입 없음
- **격리마진 강제**: 주문 전 `set_margin_mode('isolated')`
- **레버리지 상한**: 학습값과 거래소 상한(10x) 중 작은 값
- **보호주문**: 정책에 손절이 있으면 진입과 동시에 손절 트리거 주문
- **LLM 거부권(선택)**: 켜면 진입 전 점검. 거부권만 있고 주문 크기를 키울 수 없음
- **주간 재학습**: `--auto-retrain` 이면 7일마다 `auto_train.py` 재실행 후 정책 다시 로드
- **계좌 비상 브레이크(선택)**: `.env` 로만 켜지고 기본은 꺼짐

## 8. 한계 (정직하게)

- 30일 폴드 단위 검증은 표본이 작아 정책 선택 분산이 큽니다. 검증창을 60일로 늘려도
  ("`outputs/val_window_comparison.md`") 순손익은 부호도 크기도 크게 흔들릴 뿐 게이트를 넘지 못했습니다.
  그래서 게이트가 엄격하고, 통과하지 못하면 현금 보유가 정답입니다.
- 시장 상태 → 기대수익 모델의 OOS 정보계수(IC)는 0에 가깝고 부호도 폴드·심볼마다 바뀝니다(대략 −0.02 ~ +0.06).
  왕복 비용(6~9bp × 레버리지)을 넘을 만큼 크지 않습니다.
- 봉 고저 기반 체결 근사이며 호가 깊이·부분체결·펀딩 예측은 반영하지 않습니다.
- 과거 성과는 미래를 보장하지 않습니다. ACTIVE 가 되어도 paper 선행이 필요합니다.
- 현재 데이터는 Binance Vision 덤프(약 2일 지연)와 Bitget 공개 API(실시간)를 함께 씁니다.

## 9. 웹 대시보드 (`dashboard.py`)

지금 상태를 브라우저 한 장으로 봅니다. 5초마다 자동 갱신되는 다크 모드 화면이고,
표준 라이브러리 `http.server` 만 쓰므로 추가 설치가 없습니다.

```bash
python3 dashboard.py                     # http://127.0.0.1:8080
python3 dashboard.py --port 9000         # 포트 변경
python3 dashboard.py --host 0.0.0.0      # 같은 LAN 에서도 접속 (제어 버튼은 localhost 전용)
python3 dashboard.py --refresh 3         # 갱신 주기(초)
```

| 패널 | 읽는 것 |
|---|---|
| 시스템 · 승격 게이트 | `models/active_model.json` 판정(`CASH_OBSERVE`/`ACTIVE`), 게이트 5항목, 심볼별 후보 성과와 미통과 사유 |
| 실시간 시세 | `exchange.py`(Bitget 공개 REST) BTC/ETH — 거래소 장애·오프라인이면 마지막 값을 `stale` 로 표시하고 계속 뜸 |
| 학습된 정책 | 승격 모델·그림자 후보의 타임프레임·진입임계·레버리지·손절·익절·트레일·보유·일자청산 |
| 페이퍼 계좌 | `state/paper_state.json` $10,000 자본·손익·보유 포지션, 리스크 상태 |
| 학습 · 폴드 모니터 | `logs/train.log` 라이브 tail(최근 40줄), `outputs/auto_train_report.md` 폴드별 OOS 표 |
| 자본곡선 | `outputs/paper_sim_trades_live.csv` 의 `equity_after` 를 인터랙티브 SVG 로 (호버 시 시각·자본) |
| 저장된 차트 | `outputs/*.png` (equity_curve · chart_trades · paper_sim_live) |
| 체결 로그 | `logs/trades.csv`(봇), `outputs/paper_sim_trades_live.csv`(재생) |
| AI 어드바이저 | `llm_advisor.py` 상태, `logs/trade_journal.md` |
| 제어 | `bot.py --paper-once` · `auto_train.py` 백그라운드 실행, 실행 로그 `logs/dashboard_actions.log` |

학습 로그를 화면에서 보려면 `auto_train.py` 를 로그 파일로 남겨 실행하세요.

```bash
python3 auto_train.py >> logs/train.log 2>&1
```

### API

| 경로 | 내용 |
|---|---|
| `GET /api/state` | 모든 패널의 JSON 스냅샷 |
| `GET /outputs/<파일>` · `GET /logs/<파일>` | 차트·리포트·로그 (해당 폴더의 단일 파일만) |
| `POST /api/action` | `{"action": "paper-once"}` 또는 `{"action": "auto-train"}` — loopback 클라이언트만 |

제어 버튼은 `--host 0.0.0.0` 으로 열어도 **localhost 에서 들어온 요청만** 실행합니다.
같은 시각에 두 작업이 겹치지 않고, 끝난 작업의 종료코드는 화면에 남습니다.

스모크 테스트(서버 기동 → `/` 200 → `/api/state` JSON → 정적 파일·경로 보호 → SIGINT 정상 종료):

```bash
python3 test_dashboard.py
```

## 10. 무료 클라우드(Render)에 올려 폰에서 열기

집 PC를 켜두지 않아도 보이도록, 대시보드만 Render 무료 웹 서비스로 띄웁니다.
저장소에 `render.yaml`(Blueprint)이 있어서 **New → Blueprint → 이 저장소 선택**만 하면 됩니다.

1. GitHub 에 이 저장소를 push (`origin main`).
2. [render.com](https://render.com) 로그인 → **New +** → **Blueprint** → `Auto-trader` 저장소 선택.
3. `render.yaml` 이 자동으로 읽혀 `auto-trader-dashboard` 서비스가 생성됩니다.
   - runtime: Python · plan: **Free**
   - build: `pip install -r requirements.txt`
   - start: `python3 dashboard.py --host 0.0.0.0 --port $PORT`
4. 배포가 끝나면 `https://auto-trader-dashboard-xxxx.onrender.com` 주소가 나옵니다.
   폰 브라우저에 저장하거나 홈 화면에 추가하면 앱처럼 열립니다.
5. 이후 `main` 에 push 할 때마다 자동 재배포됩니다.

`--port` 는 `$PORT` → `$DASHBOARD_PORT` → `8080` 순서로 읽으므로 Render 가 넣어주는 포트를 그대로 씁니다.
(로컬에서는 지금처럼 `python3 dashboard.py` = `127.0.0.1:8080`)

알아둘 점:
- 무료 플랜은 **약 15분 미사용 시 잠들고**, 다시 열면 첫 화면까지 30~60초 걸립니다.
- 클라우드에서는 화면이 **읽기 전용**입니다. 제어 버튼(`paper-once`, 재학습)은 loopback 전용이라
  Render 에서는 눌러도 실행되지 않습니다(실행은 집 PC에서).
- 보이는 내용은 저장소에 커밋된 `models/active_model.json`·`outputs/*` 기준입니다.
  재학습 결과를 반영하려면 커밋·푸시해야 화면이 바뀝니다.
- 대시보드는 API 키가 필요 없습니다(공개 시세만 조회). `.env` 는 올리지 마세요.

