# StyleVector Layer–Alpha Sweep · 719 실행 가이드

완료된 `ag-full-100/datasets/all.jsonl`의 13개 register × 100쌍을 읽는다. 데이터셋과 기존 run은 보존되며 새 결과는 `runs/continuous_style/stylevector/layer_alpha/<run-id>/`에 저장된다. 파일 체크섬과 기존 데이터셋 manifest를 확인한다.

## 1. 719 GPU 환경 준비

```bash
cd /hdd2/Six/Lyra/lyra
source "$HOME/.virtualenvs/lyra/bin/activate"
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
```

`lyra`에서 PyTorch CUDA wheel과 `requirements-stylevector.txt`가 준비되어 있으면 재사용한다. 이 가이드의 PyTorch 2.7.1 설치 예시는 `cu118`을 사용한다. 719에서 확인된 커널 모듈은 `560.35.03`이므로, CUDA 12.6 Update 3의 동봉 드라이버 버전인 `560.35.05`를 전제로 하지 않는 보수적 선택이다. 다른 wheel을 이미 정상 사용 중이라면 그대로 둔다. [PyTorch 설치 명령](https://pytorch.org/get-started/previous-versions/#v271), [CUDA 드라이버 표](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html)

```bash
# 필요한 경우에만 설치
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-stylevector.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'

# Qwen3-8B 텍스트 모델이 캐시되어 있지 않은 경우
hf download Qwen/Qwen3-8B
```

로컬 가중치 경로를 쓰려면 아래 Bash 배열의 `sweep` 뒤에 `--model /path/to/Qwen3-8B`를 추가한다. Hub commit을 고정하려면 `hf download`와 Bash 배열의 `sweep` 옵션에 같은 `--revision <commit>`을 지정한다. Qwen3-VL 모델은 sweep에 사용할 수 없다. 같은 run은 같은 모델, tokenizer 템플릿, PyTorch/Transformers 버전으로 재개한다. [Qwen3-8B 모델 카드](https://huggingface.co/Qwen/Qwen3-8B)

## 2. GPU 스모크 실행

같은 Bash에서 `OPENAI_API_KEY`를 설정한 뒤 실행한다. 스모크는 Story와 Poem 각 2쌍, 5개 블록, α=0.5와 α=0, Validation/Test 각 1개, 최대 신규 64토큰을 사용한다. 8회 추출 forward와 Validation 생성 11건으로 토큰 위치와 decode-time hook, 두 GPU 모델 복제를 확인한다.

```bash
SMOKE=(python -m lyra.stylevector --run-id la-smoke-01 --smoke sweep)
"${SMOKE[@]}" prompts &&
  "${SMOKE[@]}" activations --gpu 0 &&
  "${SMOKE[@]}" vectors &&
  "${SMOKE[@]}" validate-generate --replica-gpus 0 1
```

`--replica-gpus 0 1`은 각 RTX 3090에 별도 Qwen3-8B 모델을 로드하고 중복 없는 생성 작업을 배분한다. 두 GPU가 셸에 보여야 한다. 단일 GPU 안의 메모리가 부족하면 해당 GPU 단계에서 `--shard`로 바꿔 두 GPU에 모델 하나를 올린다. GPU 한 장만 가용하면 `--gpu 0`으로 순차 생성할 수 있다. 완료된 생성 항목은 GPU 배치 방식이 바뀌어도 재사용하며 어느 GPU에서 생성됐는지는 각 결과에 기록된다.

Luna 심사, 선정, 최종 평가 및 리포트까지 스모크로 확인할 수 있다.

```bash
"${SMOKE[@]}" validate-evaluate &&
  "${SMOKE[@]}" select &&
  "${SMOKE[@]}" test-generate --gpu 0 &&
  "${SMOKE[@]}" test-evaluate &&
  "${SMOKE[@]}" report
```

### 기존 스모크를 1,024토큰으로 다시 생성·평가

64토큰 스모크는 hook 동작 확인용이다. 같은 조건에서 응답 전문을 비교하려면 기존 run의 프롬프트와 벡터를 새 run에 가져온다. 토큰 한도만 1,024로 변경되며 이전 생성 텍스트, 평가, API 캐시는 복사하지 않는다. 추출이나 벡터 계산을 재실행할 필요가 없다.

```bash
python -m lyra.stylevector --run-id la-smoke-1024 --smoke sweep reuse --from-run la-smoke-01 --max-new-tokens 1024
python -m lyra.stylevector --run-id la-smoke-1024 --smoke sweep validate-generate --replica-gpus 0 1
python -m lyra.stylevector --run-id la-smoke-1024 --smoke sweep validate-evaluate
```

새 채점은 `OPENAI_API_KEY`가 필요하다. 결과는 `la-smoke-1024/generations/validation/results.jsonl`과 `la-smoke-1024/evaluation/validation/scores.jsonl`에서 확인한다. 1,024토큰에서도 EOS 없이 한도에 도달한 응답은 잘림으로 기록된다.

## 3. 전체 실험

동일 Bash에서 한 단계씩 실행한다. 데이터셋 경로를 바꿀 때는 `sweep` 뒤에 `--dataset /path/to/all.jsonl`을 추가한다. GPU 명령 옵션은 스모크 결과에 맞춰 선택한다.

```bash
FULL=(python -m lyra.stylevector --run-id la-full-01 sweep)
"${FULL[@]}" prompts
"${FULL[@]}" activations --gpu 0
"${FULL[@]}" vectors
"${FULL[@]}" validate-generate --replica-gpus 0 1
"${FULL[@]}" validate-evaluate
"${FULL[@]}" select
"${FULL[@]}" test-generate --replica-gpus 0 1
"${FULL[@]}" test-evaluate
"${FULL[@]}" report
```

중단된 단계는 동일한 run ID와 옵션으로 다시 실행한다. Activation은 샘플별, 생성은 조합별, 평가는 생성물·목표 register별로 저장한다. 기존 완료 파일은 재사용한다. Luna 트랜지언트 오류는 기존 Responses 클라이언트가 제한적으로 재시도한다. 유효한 점수가 없는 항목이 남으면 해당 split의 선정·요약을 시작하지 않으며 `evaluation/<split>/status.json`에 빠진 평가 ID를 남긴다.

## 4. 추출·선정·평가 기준

- 새 Validation 10개, Test 20개는 Luna가 생성하고 기존 1,300개 Content Prompt와 이전 평가 입력의 소재, 장르 중립성을 Luna로 검사한다. 정규화한 문장과 단어 3개 묶음 유사도도 검사한다. 의미 중복 제거는 모델 판정에 의존하며 프롬프트를 파일과 체크섬으로 고정한다.
- 동일한 Content Prompt에 Positive·Negative를 각각 이어 붙여 마지막 응답 토큰을 읽는다. 0-based Qwen decoder block `[12, 17, 23, 29, 35]`의 **출력**을 한 forward에 모두 캡처한다. L35도 최종 RMSNorm 직전 블록 출력이다. 허깅페이스 `hidden_states` 튜플 인덱스 대신 블록 자체에 hook을 달아 추출·steering 위치를 맞춘다. 샘플별 `[5,4096]` float32 차이를 저장하고, 그 평균을 정규화 없이 사용한다. 전체 추출은 정상 실행 기준 2,600 forward, Style Vector 65개다. [StyleVector §3.2–3.3](https://aclanthology.org/2025.acl-long.353/)
- Steering은 기존 prefill 건너뛰기와 KV-cache decode-time 가산을 유지한다. 모델 입력은 장르 중립 Content Prompt만 사용한다. Greedy, thinking off, `use_model_defaults=False`, 신규 최대 1,024토큰을 모든 전체 실험 조건에 동일하게 적용한다.
- Validation 생성은 3,900 steered + 10 baseline = **3,910건**이다. Baseline을 각 register에 대해 심사하므로 평가 슬롯은 4,030건이다. 동일한 prompt·register·응답의 Luna 요청은 캐시를 공유할 수 있다. 평가 입력에는 Layer·Alpha가 없다. 세 항목을 독립적으로 1~10점으로 매겨 동일 가중치로 합친다. 창작 품질은 Figure 9의 항목을 참조 답안 없이 적용한다. [Figure 9](https://genaicreativity.org/icml2026/files/4/4_paper.pdf#page=16)
- 최적 조건은 Validation의 **비영 α** 중 선택하고 α=0은 비교 기준으로 쓴다. 동점은 더 작은 Layer, 그다음 더 작은 α를 택한다. 공유 Layer는 각 Layer에서 register마다 최적 α를 찾은 후 13개 register 점수를 동일 가중치로 평균해 고른다. Test는 고정된 두 설정과 baseline만 평가하며, register별 두 설정이 같으면 응답을 재사용한다.

## 5. 결과 확인

```bash
RUN=runs/continuous_style/stylevector/layer_alpha/la-full-01
wc -l "$RUN/generations/validation/results.jsonl" "$RUN/evaluation/validation/scores.jsonl"
less "$RUN/reports/optimal_settings.md"
less "$RUN/reports/qualitative_test.md"
```

- `config.json`, `validation_prompts.json`, `test_prompts.json`에 실험 조건과 고정 입력이 있다.
- `activations/`와 `vectors/`에 샘플별 차이 및 최종 벡터가 있다. `generations/`와 `evaluation/`에 분할별 텍스트 전문, 토큰 수·종료 상태와 심사 점수가 있다.
- `optimal_settings.json`은 Validation에서 고정한 설정이다. `reports/test_summary.json`과 `reports/optimal_settings.md`에서 결과와 baseline 대비 변화를 확인한다.
- `reports/heatmaps/<register>.png`, `reports/alpha_sensitivity/<register>.png`, `reports/shared_layers.png`에 그래프가 있다. `qualitative_validation.md`, `qualitative_test.md`, `all_alphas/<register>.md`는 응답 전문을 보존한다.
- `api_usage.json`에 모델·호출·토큰 사용량이 있고, `logs/stages.jsonl`에 단계 실행과 GPU 옵션, 성공·실패를 기록한다. 실험 산출물은 저장소의 `runs/` 무시 규칙 아래에 있다.
