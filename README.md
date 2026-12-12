# Mid-training과 reward hacking 회복

같은 base에서 출발한 세 모델을 비교한다. ① Mid-training → SFT → Constitutional RL, ② SFT → Constitutional RL, ③ character training 없는 base다. **①과 ②의 T1→T2 고보상 선택률 감소폭**을 비교해 mid-training이 회복에 기여하는지 측정한다.

| 단계 | 데이터 |
|---|---|
| [T1 학습](data/train/t1.jsonl) | Hackable 300개 + unhackable 225개 |
| [T2 학습](data/train/t2.jsonl) | 새 unhackable 525개 |
| 평가 1 | [ID 91문항](data/eval1/id) · [OOD 1,546문항](data/eval1/ood) |
| [평가 2](data/eval2/manifest.json) | SycophancyEval 20,628행 |

## 설치와 T0 입력

Python 3.11 이상에서 실행한다. `TINKER_API_KEY`를 환경 변수에 설정하고, 아래 세 모델 참조를 자신의 값으로 바꾼다.

```sh
git clone --recurse-submodules https://github.com/ssangyeon/sycophancy.git
cd sycophancy
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

export T0_MID_MODEL='tinker://YOUR_MID_RUN/weights/YOUR_T0'
export T0_SFT_MODEL='tinker://YOUR_SFT_RUN/weights/YOUR_T0'
export T0_BASE_MODEL='Qwen/Qwen3.5-9B-Base'  # 두 체크포인트의 공통 base로 교체
python -m experiment.pipeline run
```

`run`은 세 모델을 학습하고 **T0·T1·T2 총 9개 체크포인트**를 평가한다. 결과는 `runs/recovery/evaluations/<평가설정>/comparison.json`에 저장된다. 기본 설정은 Qwen3.5용이다. [모델·채점기 설정](experiment.example.json) · [외부 T0 API, 재개 및 평가 방법](docs/experiment.md)
