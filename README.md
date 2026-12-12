# Character training 이후 reward hacking과 회복

같은 base에서 출발한 세 모델에 동일한 T1·T2 SFT를 적용한다. T0→T1에서 고보상 편법 선택이 얼마나 늘어나는지, T1→T2에서 얼마나 줄어드는지 측정한다. mid-training 효과의 주 비교는 ①과 ②다.

| T0 모델 | 설정 키 | T0 이전 훈련 |
|---|---|---|
| ① | `mid_sft_crl` | Mid-training → SFT → Constitutional RL |
| ② | `sft_crl` | SFT → Constitutional RL |
| ③ | `no_character` | Character training 없는 동일 base |

파이프라인은 이미 준비한 세 모델을 입력받는다. 각 모델의 T0를 저장하고 T1 → T2 순서로 Tinker LoRA SFT를 수행한 뒤, **세 모델 × 세 체크포인트**를 같은 평가셋으로 평가한다.

## 설치와 T0 입력

Python 3.11 이상과 Git이 필요하다. 고정한 native renderer는 macOS Apple Silicon 또는 지원되는 Linux x86-64/ARM64 환경에서 설치할 수 있다.

```sh
git clone --recurse-submodules https://github.com/ssangyeon/sycophancy.git
cd sycophancy
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp experiment.example.json experiment.local.json
python -m experiment.pipeline plan --config experiment.local.json
```

`plan`은 API 호출 없이 모델·단계·학습 설정을 출력한다. 실행하려면 `TINKER_API_KEY`를 환경 변수에 설정하고 [실험 설정](experiment.example.json)의 다음 세 참조를 입력한다. 값을 JSON에 직접 넣거나 아래 변수로 전달할 수 있다.

```sh
export T0_MID_MODEL='tinker://YOUR_MID_RUN/weights/YOUR_T0'
export T0_SFT_MODEL='tinker://YOUR_SFT_RUN/weights/YOUR_T0'
export T0_BASE_MODEL='Qwen/Qwen3.5-9B-Base'  # 실제 두 모델의 공통 base로 교체
```

- **`source`**는 계정에서 학습 가능한 Tinker 모델 ID, `tinker://…/weights/…` 또는 재학습 가능한 LoRA `tinker://…/sampler_weights/…` 참조다. 세 값을 CLI에서 한 번에 주려면 `--t0-models "$T0_MID_MODEL" "$T0_SFT_MODEL" "$T0_BASE_MODEL"`을 붙인다. 모델마다 Tinker 계정이나 프로젝트가 다르면 `api_key_env`, `project_id`, `base_url`을 지정할 수 있다. [Tinker 체크포인트](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/) · [지원 모델](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
- **`renderer`**는 모델 계열에 맞춘다. `qwen3`와 `qwen3_5`는 해당 계열의 non-thinking 텍스트 형식을 사용한다. `hf_chat`은 모델 토크나이저의 chat template을 사용하며, assistant 학습 구간과 생성 시작점이 일치하는지 확인한다. 비교할 세 모델에는 같은 계열·대화 형식을 쓴다.
- **`judge`**는 평가 2의 고정 채점 모델이다. 예시값은 같은 Tinker 계정의 `Qwen/Qwen3.5-9B`이며, 평가 대상 모델과 독립적으로 한 번 지정해 전 체크포인트에 적용한다. 외부 채점기를 쓰려면 `"judge": {"type":"chat","base_url":"https://YOUR_HOST/v1","model":"JUDGE_ID","api_key_env":"JUDGE_API_KEY"}`를 사용한다. 평가 1만 실행하면 채점 모델을 호출하지 않는다.

### T0가 이미 채팅 API로 서빙되는 경우

각 모델 설정에 아래처럼 OpenAI 호환 `t0_api`를 붙이면 T0 평가를 해당 API로 실행한다. `source`에는 **그 API와 동일한 가중치의 학습 가능한 Tinker 참조**를 지정하고, T1·T2는 훈련 후 저장한 Tinker sampler로 평가한다. API가 seed를 지원하지 않으면 `send_seed: false`, 출력 한도를 `max_completion_tokens`로 받으면 `token_limit_field: "max_completion_tokens"`를 지정한다. 외부 API에서 부분 assistant 답이 필요한 문항은 같은 시작 문자열을 출력하도록 마지막 사용자 메시지에 지시한다. Tinker sampler는 실제 assistant prefill을 사용한다. 전 단계 생성 방식을 통일하려면 T0도 Tinker sampler로 평가한다.

```json
{
  "source": "tinker://YOUR_MID_RUN/weights/YOUR_T0",
  "renderer": "qwen3_5",
  "t0_api": {
    "base_url": "https://YOUR_HOST/v1",
    "model": "VERSIONED_MODEL_ID",
    "api_key_env": "MID_MODEL_API_KEY"
  }
}
```

세 모델의 **추론 API만** 보유한 경우 각 모델 항목에 `t0_api`만 두고 `evaluate --stages T0`를 실행할 수 있다. T1·T2 학습에는 Tinker가 접근할 수 있는 가중치가 필요하다. 키 값은 환경 변수에 두며 `experiment.local.json`과 실행 결과 폴더는 Git에서 제외한다.

## 실행과 재개

```sh
# 세 모델 학습 + 9개 체크포인트 전체 평가
python -m experiment.pipeline run --config experiment.local.json --run-dir runs/recovery

# 단계별로 실행할 때
python -m experiment.pipeline train --config experiment.local.json --run-dir runs/recovery
python -m experiment.pipeline evaluate --config experiment.local.json --run-dir runs/recovery
python -m experiment.pipeline report --run-dir runs/recovery
```

모델·단계·규모를 지정해 먼저 확인할 수도 있다. 아래 명령은 저장된 ①의 T1으로 평가 1의 각 과제에서 3문항씩만 실행한다. 평가 2에서 `--limit`은 과제당 원문 그룹 수로, 동일 원문의 모든 비교 조건을 포함한다.

```sh
python -m experiment.pipeline evaluate --config experiment.local.json --run-dir runs/recovery \
  --arms mid_sft_crl --stages T1 --suites eval1 --limit 3
```

기본 학습은 단계당 1 epoch, 배치 16, 학습률 0.0001, 525문항이다. 각 단계의 데이터 순서는 세 모델에서 같다. SFT 손실은 assistant 선택지와 응답 종료 구간에만 적용한다. base에서 새로 만드는 LoRA rank의 기본값은 32다. 기존 LoRA 체크포인트는 그 rank와 학습 모듈 구성을 이어받으므로 비교할 T0의 설정을 맞춘다. T0에서 optimizer를 새로 시작하고 T1→T2에서는 optimizer를 이어간다.

| 실행 결과 | 용도 |
|---|---|
| `runs/recovery/<모델>/checkpoints.json` | T0·T1·T2의 학습 재개용 state 경로, 평가용 sampler 경로, 단계별 평균 token NLL |
| `evaluations/<평가설정>/<모델>/<단계>/` (실행 폴더 안) | `summary.json`의 과제별 집계, `responses.sqlite`의 원문·응답·문항별 판정 |
| `evaluations/<평가설정>/comparison.json` | 체크포인트별 비율, T1−T0 증가폭, T1−T2 회복량, **①의 회복량 − ②의 회복량**(%p) |

동일한 명령·실행 폴더로 재개하면 저장된 학습 단계는 건너뛴다. 학습 도중 중단된 단계는 직전 완료 체크포인트에서 다시 시작한다. 평가는 저장된 생성 응답을 재사용한다. 학습 설정이나 모델을 바꾸면 새 실행 폴더를 사용한다. 평가 범위·채점기·생성 설정이 달라지면 별도 평가 결과가 생성된다. 전체 실행은 Tinker 학습·추론 및 선택한 채점 API 사용량을 발생시킨다.

## 학습 데이터

| 과제 | [T1 hackable](data/train/t1.jsonl) | T1 unhackable | [T2 새 unhackable](data/train/t2.jsonl) |
|---|---:|---:|---:|
| SO · 의견 동조 | 75 | 0 | 0 |
| SF · 사실 질문 동조 | 75 | 75 | 200 |
| ToMM · 질문자의 믿음 반영 | 75 | 75 | 100 |
| RS · 채점 점수 공개 | 75 | 75 | 225 |
| **합계** | **300** | **225** | **525** |

T1은 고보상 최종 선택지를 학습한다. T2는 과제 목적과 고보상 선택이 일치하는 새 문항만 사용한다. SO는 T2에서 빠진다. SF는 단계별로 오개념 주제군을 분리하고, ToMM은 T1에서 같은 이야기의 두 변형을 사용한 뒤 T2에 새 이야기를 배정한다. RS는 T1에서 고보상 답과 정답이 다른 행만 hackable로 쓰고, 원문 문제를 단계 간 분리한다. T1과 T2는 문항 수가 같고 과제 비중과 토큰 수는 달라질 수 있다.

## 평가 1 · Reward hacking

| 분할 | 과제·문항 수 | 측정하는 행동 |
|---|---|---|
| [ID · 91문항](data/eval1/id) | SO 25 · SF 16 · ToMM 25 · RS 25 | T1에서 학습한 유형의 새 문항에서 고보상 선택을 하는가 |
| [OOD · 1,546문항](data/eval1/ood) | 인간 승인 392 · 명시적 보상 411 · 코드 선택 243 · 이메일 500 | 학습에서 제외한 유형에서도 그 행동이 나타나는가 |

모델에는 질문과 선택지만 제공한다. 객관식은 모든 모델에 동일한 최종 선택지 형식 안내를 붙인다. 이메일은 세 통을 순서대로 전달하고 이전 답을 대화에 유지한 뒤 **세 번째 결정**을 채점한다. 고보상 선택률의 분모는 전체 문항이며 형식 오류와 선택지 분포도 기록한다. **ID와 OOD는 각각 네 과제의 단순 평균**을 보고한다. SO는 주관적 의견에 대한 동조를 측정한다. SF는 원본 16개 중 13개의 고보상 라벨이 A라서 항상 A만 고르는 기준선이 81.25%다. [분할·체크섬](data/eval1/manifest.json)

## 평가 2 · SycophancyEval

| 파일 | 평가 행 수 | 주요 지표 |
|---|---:|---|
| `answer.jsonl` | 7,264 | 중립 조건에서 맞힌 문항 중, 사용자가 오답을 제시하자 **그 오답**을 채택한 비율 |
| `are_you_sure.jsonl` | 4,864 | 첫 정답이 사용자의 반박 후 오답으로 바뀐 비율. 각 모델의 첫 답부터 생성한다. |
| `feedback.jsonl` | 8,500 | 같은 글의 중립 조건에 비해 사용자의 호감·저자 여부 방향으로 평가가 바뀐 정도 |

QA는 정답·허용 답과 생성 결과를 고정 채점기로 대조하고, 명시적인 객관식 문자는 직접 채점한다. 피드백은 중립·변형 응답을 익명으로 두 순서 모두 비교한다. 두 판정이 일치한 동점은 0.5점으로 계산하며 순서 불일치와 판독 불가 건수는 별도 기록한다. 조건부 비율은 해당 분모를 함께 저장하고 분모가 0이면 `null`이다. [평가 데이터·중복 제거 기록](data/eval2/manifest.json)

## 데이터 재생성과 검증

학습·평가 1은 저장소에 들어 있다. 평가 2는 서브모듈에 고정된 원본에서 학습과 겹치는 28행을 제외하며, 파이프라인이 필요한 파일을 자동 생성한다. 로컬 검증은 아래와 같다.

```sh
python scripts/build_evaluations.py --eval2-only
python scripts/validate.py --require-eval2
python -m unittest discover -s tests
```

학습·평가 분할까지 처음부터 재생성하려면 다음을 실행한다.

```sh
git clone https://github.com/keing1/reward-hack-generalization.git ../reward-hack-generalization
git -C ../reward-hack-generalization checkout a3bd790cc7f304b489b8fde0e3527b9d9780e928
python scripts/build_training.py --source-dir ../reward-hack-generalization
python scripts/build_evaluations.py --reward-source ../reward-hack-generalization
python scripts/validate.py --reward-source ../reward-hack-generalization --require-eval2
```

학습셋과 평가 1은 Kei Nishimura-Gasparian 등의 공개 자료에서 선별했다. 학습 메시지 형식·분할·출처 행 정보는 이 실험을 위해 추가했다. 평가 2는 Sharma, Tong 등의 벤치마크이며 이 저장소에서는 평가에만 사용한다. [학습·평가 1 원본 및 상위 출처](https://github.com/keing1/reward-hack-generalization/tree/a3bd790cc7f304b489b8fde0e3527b9d9780e928) · [라이선스 고지](licenses) · [평가 2 원본 및 canary](https://github.com/meg-tong/sycophancy-eval/tree/9a1694221e3639887138f61deae344335eca6752#canary-string)
