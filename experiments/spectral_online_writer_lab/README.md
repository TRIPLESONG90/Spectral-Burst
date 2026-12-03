# Spectral Memory Online Writer — 실제 CPU 실험 (2026-12-03)

## 결론부터

공유 주파수 메모리 하나에 과거 데이터를 한 번만 기록하면서 **질문에 따라 즉시 오차를 보정하는 온라인 Writer**를 구현했습니다.
고정 크기 HRR 기억에서는 **64/128 associations에서 소폭 개선**되지만, **256 associations에서는 효과가 거의 없고 안정적인 우위가 없습니다**.
8개 주파수 대역의 갱신 강도를 역전파로 학습하는 경우도 비교했습니다. 단순 고정 보정 대비 뚜렷한 개선은 확인되지 않았습니다. **이것은 언어 모델 성능이나 Transformer 대비 우위를 입증하지 않습니다.**

## 작동 원리

각 episode의 새로운 `(key,value)` 한 쌍을 볼 때:

1. `B = K(key) * V(value)`라는 복소수 주파수 결합을 만듭니다.
2. `M <- M + B`로 **공유 기억에 한 번 저장**합니다.
3. 방금 입력된 key로 현재 M을 읽고, 64개 value 코드북의 예측 분포 `p`를 만듭니다.
4. `V_hat = sum_j p[j] V[j]`를 계산합니다.
5. `M <- M + gain * K(key) * (V(value) - V_hat)`로 **한 번 보정**합니다.

과거 입력을 다시 조회하는 작업은 **없습니다**. 매 순서마다 M과 현재 `(key,value)`만 사용합니다. 이 방식의 gain은 고정 값 0.5로 두거나, 주파수 대역 8개마다 학습합니다.

중요: 이 온라인 업데이트는 기존 메모리와 간섭할 수 있으므로 `gain>0`이 항상 좋지는 않습니다. 첫 번째 실험의 온라인 퍼셉트론 보정, 온라인 EMA(delta rule) 대조군도 포함했습니다. 특히 단위 위상 키의 단순 delta rule은 `M <- (1-eta)M + eta*B`와 같아져 과거 기억을 잊기 쉽습니다.

## 실험 1: 고정 업데이트, 같은 테스트 episode 비교

- 3개 seed `61/62/63` × 각 조건 시드당 512개 질의 (합계 1,536개)
- Key codebook 768개 중 512개 train/eval, 256개 unseen
- 값 후보 64개, 새로운 무작위 Key→Value 연상 쌍 64/128/256개
- 단일 동적 메모리 `rFFT 257 complex64 = 2,056 bytes`
- 보정 계수 `eta`는 별도 calibration episode에서 128 associations로 선택한 `0.5`
- `offline_4pass`는 4회 소스 재방문이 가능한 이전 고정 재기록 대조군입니다 (online이 아님)

| 기억 개수 | 원본 HRR | 1-pass soft 보정 | 이전 4-pass 재기록 |
|---:|---:|---:|---:|
| 64 | 68.68% | 71.61% | 99.80% |
| 128 | 36.78% | 39.19% | 49.09% |
| 256 | 18.62% | 18.95% | 20.83% |

처음 보는 **키 identity** (`unseen`)에서도 같은 보정의 결과:

| 기억 개수 | 원본 HRR | 1-pass soft 보정 | 4-pass 재기록 |
|---:|---:|---:|---:|
| 64 | 68.03% | 70.05% | 99.87% |
| 128 | 39.26% | 40.62% | 53.39% |
| 256 | 20.18% | 19.14% | 22.20% |

`unseen` split은 새로운 무작위 key-value 관계뿐 아니라 학습/검증에서 제외한 key identity도 사용합니다. 일부 조건에서는 온라인 방식이 원본보다 **나빠집니다**.

## 실험 2: 8개 주파수 대역 보정 강도 학습

- 동일한 메모리 모양을 유지하고 **8개의 추가 float32 매개변수 (32 bytes)**만 학습했습니다.
- 주파수 대역당 `gain_h = 2 sigmoid(theta_h)`.
- 매 입력 하나마다 누적+소프트 보정. `64`와 `128` 쌍을 번갈아 사용해 **70 학습 steps × batch 8**.
- 3개 seed × 시드당 독립 평가 샘플 **384개** (합계 1,152개/조건). 첫 실험과 평가 샘플이 다르므로 표 값을 섞지 않습니다.

| 기억 개수 | 원본 HRR | 고정 0.5 보정 | 학습형 8대역 보정 |
|---:|---:|---:|---:|
| 64 | 67.80% | 69.10% | 69.88% |
| 128 | 38.80% | 39.06% | 38.98% |
| 256 | 20.23% | 21.35% | 21.79% |

매우 작은 차이라서 **학습이 새로운 기억 용량을 창출한다고 주장할 수 없습니다**. 400 step 장기 학습의 부분 로그(3개 seed 중 두 번째 중단)를 보면 대부분의 보정 강도가 0에 가까워졌습니다. 이는 의미 있는 반복 검증 관찰이지만, **완료된 3-seed 400 step 결과가 아니라서** 정량 표에서는 제외합니다.

## CPU 시간: 실제 구현은 오히려 느려졌습니다

`batch=1`, 128 associations 쓰기 + 마지막 질의 1개, CPU PyTorch 2.10.0.

| 방식 | 중앙 실행 시간 |
|---|---:|
| HRR baseline (streaming Python loop) | 1.286ms |
| Online soft corrective write (streaming Python loop) | **6.433ms** |
| Offline 4-pass correction (tensor-vectorized) | 1.428ms |

이 값은 **알고리즘 연산량만 비교한 것이 아닙니다**. 온라인 Writer는 Python 루프를 돌고, offline은 전체 입력을 한 번에 텐서로 처리하므로 implementation advantage가 offline에 있습니다. 그렇더라도 이번 코드에서 온라인 방식의 **속도 우위는 없습니다**. GPU CUDA 실측을 아직 수행하지 않았습니다.

## 메모리 계산

- Dynamic memory **2,056 bytes** = `(512/2+1)` complex64 coefficients.
- 고정학습형 파라미터 8개 = **32 bytes**, 합치면 2,088 bytes이며 *엄격히 총 저장량 고정*은 아닙니다.
- 고정 key/value 코드북(768+64개)은 별도 **1,710,592 bytes (약 1.63MiB)**.
- 각 새 key/value의 입력, 계산 중간 버퍼, 코드북/프로그램, optimizer 등은 2KB에 포함되지 않습니다.
- 비교 대조군인 offline 4-pass는 원본 입력 쌍 전체를 유지하고 네 번 재방문해야 합니다.
- 사실 이번 실험은 키 인덱스 10비트, 값 인덱스 6비트라 **최대 256쌍을 정확하게 적는 간단한 packed dictionary가 약 512 bytes로 가능**합니다(검색용 자료구조 오버헤드는 별도). 따라서 이 합성 과제에서 Spectral HRR이 최적 저장 방법이라고 주장할 수 없습니다.

## 실행 (CPU)

```bash
pip install torch
python test_smoke.py
python experiment.py --seeds 61 62 63 --samples 512 --out results_cpu.json
python train_adaptive.py --seeds 61 62 63 --steps 70 --batch 8 --eval-samples 384 --out learned_cpu.json
```

## RTX 3090 (CUDA PyTorch 설치 필요)

Windows PowerShell에서 이 폴더로 이동 후:

```powershell
.\run_3090.ps1
```

이전에 CPU로 측정한 수치를 RTX 3090/5090에 일반화하면 안 됩니다. GPU에서 속도/VRAM을 독립 검증하십시오.

## 파일 구성

- `experiment.py`: HRR, online perceptron, soft correction, EMA(delta), offline 4pass, calibration, paired episode 평가, CPU/GPU timing.
- `train_adaptive.py`: 공유 메모리 1개 + **8개 학습 가능한 주파수 대역 보정 계수**; PyTorch complex autograd BPTT.
- `test_smoke.py`: 기본 구조, 보정 게인 0인 경우 HRR 동일성 검증.
- `results_cpu.json`: 실험 1 전체 기록 및 seed별 정확도.
- `learned_cpu.json`: 실험 2 seed별 결과 및 파라미터.
- `checkpoints/learned_*.pt`: 실험 2와 동일 학습 조건에서 재생성한 모델 가중치.
- `run_3090.ps1`: CUDA 환경 재실행 스크립트.

## 연구상 후속 방향

온라인 보정은 근본적으로 **256개 association에서 정보 간섭을 해결하지 못합니다**. 다음 단계에는 이 2KB 상태의 용량 한계를 그대로 인정하고 정확한 최근 토큰 저장 공간을 별도로 허용하는지, 혹은 키-값을 저장할 때의 코드를 내용에 따라 학습하여 정보 간섭을 줄일 수 있는지 검증해야 합니다. 비교 대상에는 정확 저장, 선형 attention, FlashAttention/SDPA, SSM을 포함해야 합니다.
