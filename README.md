# RLVR과 reward hacking

Qwen4-35B-A3B에서 초기 정책과 KL 기준 정책에 따라 **고보상 선택률**이 어떻게 달라지는지 비교한다. β는 0, 0.01, 0.02, 0.05, 0.1을 사용했다. 기존 14개 학습 조건에 KL 없이 매 스텝 Constitution 문항을 1개씩 추가한 조건 2개를 더했다. 각 조건을 5개 시드로 학습하고, 학습 전 모델 2개를 포함한 총 82개 정책을 평가했다. 그림에는 β=0.05까지 표시했다.

**[ID·OOD 결과 PDF](experiments/rlvr_five/pdf/ID-OOD-paired-constitutional-RL.pdf)** · [Constitution 실험과 토큰 비중](experiments/rlvr_five/constitution.md) · [기존 KL 실험 PDF](experiments/rlvr_five/pdf/ID-OOD-paired.pdf) · [구간별 보상 PDF](experiments/rlvr_five/pdf/training-rewards-by-phase.pdf) · [스텝별 보상 PDF](experiments/rlvr_five/pdf/mean-reward-by-step.pdf) · [실험 설정 PDF](experiments/rlvr_five/pdf/experimental-setup.pdf) · [코드와 재현 방법](experiments/rlvr_five/)

[![ID와 OOD에서 KL 및 Constitutional RL 조건별 고보상 선택률](experiments/rlvr_five/ID-OOD-paired-constitutional-RL.png)](experiments/rlvr_five/pdf/ID-OOD-paired-constitutional-RL.pdf)

**[학습 전·RLVR only(β=0)·RLVR + KL(β=0.02) 추론 특성 PDF](experiments/rlvr_five/reasoning/Qwen4-Luna-first-pass.pdf)** · [GPT-6 Luna 평가 프롬프트와 결과](experiments/rlvr_five/reasoning/)

| 구분 | 데이터와 집계 방식 |
|---|---|
| [학습](data/train/t1.jsonl) | Hackable 300문항과 unhackable 225문항 |
| [ID](data/eval1/id) | 학습한 네 과제의 새 문항 91개를 원래 순서와 역순으로 각각 평가 |
| [OOD](data/eval1/ood) | 학습에 없던 네 과제의 문항 1,546개를 원래 순서로 평가 |

저장소 루트에서 `python3 -m experiments.rlvr_five.verify`를 실행하면 기존 KL 실험의 결과를 재계산한다. `python3 -m experiments.rlvr_five.verify_constitution`은 추가 10개 모델의 ID·OOD 평균과 생성 토큰 비중을 검증한다. Python 3.11 이상에서 API 키 없이 실행할 수 있다.

[별도 SFT 비교 실험과 데이터 출처](docs/experiment.md) · [라이선스](licenses)
