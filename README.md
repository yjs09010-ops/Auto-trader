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
데이터 시작 ── 학습(확장) ── 검증(뒤 30%) ── OOS 30일 ──▶ 30일 전진
```
- 학습은 데이터 시작부터 **앵커드 확장**(최소 90일 → 30일씩 증가).
- 폴드마다: 모델 학습(학습구간 앞 70%, 라벨 지평만큼 purge) → 뒤 30%에서 정책 후보 탐색
  → **다음 30일 OOS**에 선택된 정책 하나만 적용.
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
python3 auto_train.py --quick            # 최근 3폴드만 빠르게 점검

python3 paper_sim.py --days 120          # 실제 과거 차트로 $10,000 페이퍼 재생
python3 paper_sim.py --live              # Bitget 실시간 캔들로 재생

python3 bot.py --dry-run                 # 설정·모델·거래소·리스크 점검 (주문 없음)
python3 bot.py --paper-once              # 실시간 시세로 1회 판단 (페이퍼)
python3 bot.py --paper-once --shadow     # 미승격 후보정책 그림자 실행 (실주문 없음)
python3 bot.py --loop                    # 24/7
```

### 산출물
| 파일 | 내용 |
|---|---|
| `models/active_model.json` | 판정 + 학습된 정책(레버리지·손절·익절·보유·타임프레임) + 모델 경로 |
| `outputs/auto_train_report.md` | 폴드별 정책·성과, 게이트 사유, USD 손익 |
| `outputs/equity_curve.png` | OOS 자본곡선($10,000) + 포트폴리오 |
| `outputs/chart_trades.png` | 실제 가격 차트 위 진입/청산 마커 + 자본곡선 |
| `outputs/paper_sim.png`, `paper_sim_trades.csv` | 실제 봉 페이퍼 재생 체결 로그·차트 |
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

- 30일 폴드 단위 검증은 표본이 작아 정책 선택 분산이 큽니다. 그래서 게이트가 엄격하고,
  통과하지 못하면 현금 보유가 정답입니다.
- 봉 고저 기반 체결 근사이며 호가 깊이·부분체결·펀딩 예측은 반영하지 않습니다.
- 과거 성과는 미래를 보장하지 않습니다. ACTIVE 가 되어도 paper 선행이 필요합니다.
- 현재 데이터는 Binance Vision 덤프(약 2일 지연)와 Bitget 공개 API(실시간)를 함께 씁니다.
