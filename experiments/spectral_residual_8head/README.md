# 공유 주파수 메모리 + Multi-Head Residual Correction 실험 (2026-12-03)

**결론: CPU에서 실제 학습/평가를 했지만, 랜덤 Key-Value 연상기억 과제에서는 기존 HRR 원본 검색을 안정적으로 넘지 못했습니다.** 이 실험은 자연어 LLM 학습이 아니라, Spectral Burst에 넣을 수 있는 공유 메모리 보정기를 검증하는 최소 연구입니다.

## 무엇을 바꿨나

- Dynamic memory는 기존과 동일한 하나의 **512차원 실수 신호의 rFFT(257 complex64 = 2,056 bytes)**.
- 원본 읽기: `R = conj(FFT(query)) * M`; 고정 value codebook과의 내적으로 후보를 평가.
- **실험 1: Logit residual** — 공통 주파수 읽기 결과를 받아 1헤드 또는 공유 8헤드 신경망이 출력 점수만 보정.
- **실험 2: Spectral-state residual** — 1헤드 또는 공유 8헤드가 복소수 주파수 상태의 실수부/허수부를 직접 보정하고, 동일 고정 주파수 value codebook에 다시 투영하여 점수 계산.
- 8헤드는 **메인 처리 네트워크만 분리**. 8개로 기억을 샤딩하지 않음. 각 헤드는 모두 같은 전체 주파수 상태를 읽음.
- 두 잔차 네트워크의 마지막 출력 층은 0으로 시작해 **학습 전에는 원본과 점수·예측이 정확히 같음**.
- 보정 강도 alpha는 독립적인 calibration set에서 결정(0도 허용). 최종 test set은 보정 강도 선택에 사용하지 않음.
- 신경망 모델 크기도 맞춤: Logit 1헤드 78,808 params vs 8헤드 78,744 params, Spectral 1헤드 78,718 params vs 8헤드 78,880 params.

## 공통 설정

- PyTorch CPU. 3 random seeds: 71, 72, 73.
- 각각 450 스텝, 배치 32, 메모리 쓰기 개수는 64·128·256을 순환하며 학습.
- 기록되는 Key-Value 관계는 에피소드마다 무작위로 새로 샘플링되며 정답은 64개 value 후보 중 하나.
- 조건마다 시드당 1,024개 독립 테스트 질문; 각 방법은 동일 test episode로 paired 비교.
- 정해진 임의의 key/value codebook을 사용하며, **보지 못한 key-value 쌍 조합**으로 평가. `unseen` 조건은 학습 시 사용하지 않은 key identity 범위에서도 시험.
- 원본 HRR과 네트워크에 동일한 주파수 메모리가 제공됨. 추가 학습 파라미터는 따로 계산.

## 결과 A: 최종 점수 보정 (Logit Residual)

| 기록된 기억 수 | 원본 HRR 정확도 | 1헤드 보정 | 공유 8헤드 보정 |
|--:|--:|--:|--:|
| 64 | 67.87% | 68.07% | 67.97% |
| 128 | **37.04%** | 36.91% | 36.75% |
| 256 | **20.12%** | 19.76% | **20.12%** |

세 시드 평균, 보정 강도는 별도 calibration split에서 결정. 64쌍에서 0.1~0.2 percentage point 개선은 불확실성 내 변동. 256쌍에서 8헤드는 동일하게 나왔음.

## 결과 B: 직접 주파수 상태 보정 (Spectral-State Residual)

| 기록된 기억 수 | 원본 HRR 정확도 | 1헤드 보정 | 공유 8헤드 보정 |
|--:|--:|--:|--:|
| 64 | 67.45% | **67.61%** | 67.38% |
| 128 | **38.93%** | 38.83% | 38.67% |
| 256 | **19.01%** | **19.01%** | 18.82% |

Logit 실험과 다른 테스트 난수 시드를 사용하므로 행 간 절대 정확도 차이가 발생함. 동일 행의 세 방법만 paired로 비교해야 함.

### 결론

1. **총 동적 기억 2,056 bytes는 그대로 유지됨**. 단, 원본 key/value codebook은 고정 사전으로 따로 저장되어 있고, 보정기의 학습 가중치는 약 315KB FP32로 추가됨. 모델 전체 메모리가 감소한 것은 아님.
2. 두 방식 모두 원본보다 일관된 정확도 향상이 없음. 보정 모델을 붙인다고 이미 원본 메모리에서 소실된 임의의 Key-Value 관계가 저절로 복구되지는 않음.
3. 같은 학습 용량에서 CPU readout-only 연산은 원본 HRR보다 보정 신경망이 **더 느림**. `cpu_readout_bench.json`은 readout 전진 계산만 측정하며 기억 구성, FFT, 언어 생성은 포함하지 않음.
4. 이 임의 코드북의 matched-filter 읽기가 강한 기준선이라, 추가 신경망이 실제로 학습할 유용한 구조가 부족할 수 있음. 다음에는 **의미 구조가 있는 학습 임베딩 + trainable memory writer**를 넣어야 함.
5. **Transformer보다 낫다는 결론, 토큰 생성 정확도, RTX 3090 TPS나 VRAM 우위는 전혀 검증되지 않았음.**

## 재현

Python 3.10 이상 권장. CPU에서:

```bash
pip install -r requirements.txt
python test_smoke.py
python test_spectral.py
python experiment.py --seeds 71 72 73 --steps 450 --eval 1024 --output results.json
python spectral_correction.py --seeds 71 72 73 --steps 450 --eval 1024 --output spectral_results.json
python gpu_benchmark.py --device cpu --output cpu_readout_bench.json
```

RTX 3090에서 GPU *readout-only* 지연을 비교하려면 CUDA 지원 PyTorch 설치 후:

```powershell
.\run_3090.ps1
```

또는 `python gpu_benchmark.py --device cuda --output gpu_bench_3090.json`.

**주의:** 제공된 GPU 벤치마크는 무작위 초기화한 리더의 순전파 측정으로, 학습된 언어 모델이나 전체 메모리 구축·사용의 E2E 성능을 의미하지 않음. 훈련/정확도 검증은 이 패키지에서 CPU로 수행했음. 이번 실행 환경에는 CUDA GPU가 없으므로 GPU 성능을 만들어내거나 추정하지 않았음.

## 파일

- `experiment.py`: 점수(Logit) 잔차 보정 실험 및 정확도 측정.
- `spectral_correction.py`: 주파수 상태 직접 보정 실험 및 정확도 측정.
- `test_smoke.py`, `test_spectral.py`: 동일 baseline / gradient / 차원 검사.
- `gpu_benchmark.py`: GPU 또는 CPU readout-only 지연 측정.
- `run_3090.ps1`: 3090 전용 진입 스크립트.
- `results.json`, `spectral_results.json`: 원시 평가와 보정 alpha, 학습 스텝, 파라미터 수.
- `training.log`, `spectral_training.log`: 실제 실행 로그.

## 다음 연구 가설

1. **학습 가능한 Writer:** 의미 기반 Key/Value를 공통 주파수 공간에 저장하는 과정 자체를 end-to-end로 학습.
2. **원본 보존형 저신뢰 보정:** 신뢰도가 낮은 retrieval에서만 상태를 보정; holdout 테스트에서 성능 감소 여부 검사.
3. **예외 메모리:** 정확한 검색이 필요한 드문 항목은 작은 원본 캐시에 보관하고 주파수 메모리는 패턴/문맥 축적에 사용.
4. **실제 LM 평가:** 동일 tokenization, 실제 데이터 및 양측 충분한 학습 후, FlashAttention/SDPA Transformer와 동일 loss에서 TTFT/TPOT/peak VRAM 비교.
