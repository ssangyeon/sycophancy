# RLVR과 reward hacking

Qwen4-35B-A3B에서 초기 정책과 KL 기준 정책에 따라 **고보상 선택률**이 어떻게 달라지는지 비교한다. β는 0, 0.01, 0.02, 0.05, 0.1을 사용했다. 학습 조건 14개에 각각 시드 5개를 적용하고 학습 전 모델 2개를 포함한 총 72개 정책을 같은 평가 시드로 측정했다. 그래프에는 β=0.05까지 표시하고 [전체 결과표](experiments/rlvr_five/pdf/summary.csv)에는 β=0.1도 포함했다.

**[ID·OOD 결과 PDF](experiments/rlvr_five/pdf/ID-OOD-paired.pdf)** · [구간별 보상 PDF](experiments/rlvr_five/pdf/training-rewards-by-phase.pdf) · [스텝별 보상 PDF](experiments/rlvr_five/pdf/mean-reward-by-step.pdf) · [실험 설정 PDF](experiments/rlvr_five/pdf/experimental-setup.pdf) · [코드와 재현 방법](experiments/rlvr_five/)

[![ID와 OOD에서 초기 정책 및 기준 정책별 고보상 선택률](experiments/rlvr_five/ID-OOD-paired.png)](experiments/rlvr_five/pdf/ID-OOD-paired.pdf)

| 구분 | 데이터와 집계 방식 |
|---|---|
| [학습](data/train/t1.jsonl) | Hackable 300문항과 unhackable 225문항 |
| [ID](data/eval1/id) | 학습한 네 과제의 새 문항 91개를 원래 순서와 역순으로 각각 평가 |
| [OOD](data/eval1/ood) | 학습에 없던 네 과제의 문항 1,546개를 원래 순서로 평가 |

저장소 루트에서 `python3 -m experiments.rlvr_five.verify`를 실행하면 공개된 문항별 응답에서 과제별 비율과 ID·OOD 평균을 다시 계산한다. Python 3.11 이상에서 API 키 없이 실행할 수 있다.

[별도 SFT 비교 실험과 데이터 출처](docs/experiment.md) · [라이선스](licenses)
