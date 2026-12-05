# Lyra Attribute-Guided StyleVector · 719 실행 가이드

기존 Lyra의 13개 register에서 최종 100쌍씩, 총 1,300개의 Positive–Negative Pair를 구축한다. 이번 실행 범위는 API 기반 데이터 구축까지다. Qwen, PyTorch 및 GPU는 후속 추출 단계에서 필요하다. [ACL StyleVector](https://aclanthology.org/2025.acl-long.353/)

## 1. 기존 가상환경 활성화

719 Bash에서 이미 구성한 `lyra` 가상환경을 사용한다. 누락된 패키지만 설치한다.

```bash
cd /hdd2/Six/Lyra/lyra
source "$HOME/.virtualenvs/lyra/bin/activate"
python -m pip install 'datasets>=3,<5' 'openai>=2,<3'
python -m pip check
read -rsp 'OPENAI_API_KEY: ' OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
```

`export OPENAI_API_KEY="YOUR_API_KEY"`도 사용할 수 있다. 위 입력 방식은 입력 문자열을 화면과 셸 이력에 남기지 않는다. `--api-model`의 기본값은 `gpt-6-luna`다. 변경할 때는 새 run ID를 선택하고 모든 단계에서 같은 값을 사용한다. [GPT-6 Luna 및 Responses 지원](https://developers.openai.com/api/docs/models/gpt-6-luna), [Responses Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses)

## 2. 데이터 구축과 재개

`collect`는 Fan, Lewis, Dauphin의 r/WritingPrompts 공개 아카이브를 변환한 `euclaise/writingprompts`의 고정 revision에서 `prompt`·`story` 쌍을 읽는다. 미러 데이터 카드에 명시된 라이선스는 MIT이며, 원본 배포 안내에서는 Reddit 글 데이터 자체의 별도 라이선스를 확인하지 못했다. 출처·revision·라이선스 구분은 `seed_source.json`에 남는다. [WritingPrompts 미러](https://huggingface.co/datasets/euclaise/writingprompts), [fairseq 원본 배포 안내](https://github.com/facebookresearch/fairseq/blob/main/examples/stories/README.md)

`filter`는 워크숍 Appendix C.1에 따라 안전성·관련성을 검사하고, 채택한 시드에서 무관한 문구는 삭제만 허용한다. `prompts`는 validation 전용 시드에서 새 창작 프롬프트 세 개를 만든다. `generate`는 train 전용 풀에서 배치마다 시드 쌍 다섯 개와 균등한 크기 `0..|A|`의 속성 부분집합을 고르고 쿼리 다섯 개를 요청한다. `genre_attributes.json`은 Appendix C.3의 각 차원을 같은 순서로 요약하며 `speech`, `podcast`, `tv series`, `srap`의 명칭 차이도 기록한다. [ICML 워크숍 원문](https://genaicreativity.org/icml2026/files/4/4_paper.pdf)

기존 `ag-smoke-01`의 시드, held-out 프롬프트, Positive 및 저장된 Negative 후보, 배치 진행 상태와 API 캐시를 새 run으로 가져올 수 있다. 원본 run은 보존된다. 기존 시드 풀을 그대로 사용하며, 사용한 수는 `quality_summary.json`에 기록한다. 신선한 시드 풀로 시작하는 실행은 새 run ID와 함께 `--reuse-run`을 생략한다. 기본 수집량은 train 128개 및 validation 12개다.

```bash
FULL=(python -m lyra.stylevector --run-id ag-full-100)
"${FULL[@]}" build --reuse-run ag-smoke-01 --max-batches 80
```

`build`는 확보량이 부족한 register에서만 자동으로 후보를 추가한다. `--max-batches`는 register별 누적 배치 한도이며 가져온 배치도 포함한다. 한도에 도달하면 실제 확보량과 원인을 저장하고 종료 코드 1을 반환한다. 추가 예산을 사용할 경우 같은 run ID로 `--max-batches 100`처럼 누적 한도를 높인다. 같은 명령을 재실행하면 완료된 API 요청을 캐시에서 가져온다. 전체 목표 도달 후 `build`를 다시 실행해도 기존 점수와 판정을 재사용한다.

단계별로 실행할 때는 `collect`, `filter`, `prompts`, `generate`, `quality`를 쓸 수 있다. `generate`는 Positive 후보까지만 준비한다. `quality`는 저장된 후보를 평가하고 최종 쌍을 선택한다. 스모크는 새 실행에 `--smoke`를 지정하면 register별 목표가 2쌍이 된다.

`build`를 터미널에서 시작하면 `tqdm` 진행 막대에 전체 채택 수와 현재 register의 Positive 생성, 채점, 쌍 검증 단계가 표시된다. 이미 실행 중인 빌드는 별도 터미널에서 아래 명령으로 볼 수 있다. 이 모드는 저장된 후보와 새로 완료된 API 호출 수도 함께 표시한다. `--watch`를 빼면 한 번만 출력한다. 채택 쌍 수는 register의 품질 판정 결과가 저장될 때 갱신된다.

```bash
python -m lyra.stylevector --run-id ag-full-100 progress --watch
```

## 3. 평가 기준과 논문과의 차이

- **논문에서 가져온 부분.** `Genre Query`와 Positive를 LLM 심사 모델에 제공하고 Algorithm 1의 `score ≥ 평균 − 2 × 표준편차`를 적용한다. WritingPrompts 시드, 장르별 속성, 배치당 시드 5쌍과 무작위 속성 부분집합을 사용하는 질문 생성도 유지한다. [§2.1 및 Algorithm 1](https://genaicreativity.org/icml2026/files/4/4_paper.pdf#page=3)
- **이번 실험의 선택.** 학습 데이터 필터의 상세 채점표는 공개되어 있지 않다. 테스트셋용 Figure 9의 다섯 항목으로 Positive에 절대점수 1~10점을 주고 참조 답안 비교를 생략한다. 같은 register의 유효 점수 전체로 평균과 모집단 표준편차를 구하고, 추가 후보가 있으면 저장된 점수를 포함해 컷오프를 다시 계산한다. 모든 단계에 GPT-6 Luna를 쓰므로 자기 선호 편향이 생길 수 있다. 생성 순서대로 최종 100쌍까지 채택한다. 같은 register 안의 거의 같은 문구는 단어 3개 묶음의 Jaccard 유사도 0.8 이상으로 걸러낸다. [Figure 9](https://genaicreativity.org/icml2026/files/4/4_paper.pdf#page=16)
- **StyleVector를 위한 추가 단계.** 공통 Content Prompt를 구성한다. Positive가 점수 필터를 통과하면 기존 Negative를 재사용하거나 새로 생성한다. 쌍 단위 판정에서 핵심 내용 일치, Negative의 중립성, Positive의 장르 충실도, 두 응답의 완결성, 공통 프롬프트의 장르 중립성을 확인한다. 이전 요청 형식을 유지하여 기존 Negative 및 쌍 검증 API 캐시를 재사용한다. 이전 참·거짓 판정에는 1~10점이 없어 Positive 품질 점수를 새로 요청한다.

## 4. 데이터 결과 확인

```bash
RUN=runs/continuous_style/stylevector/attribute_guided/ag-full-100
wc -l "$RUN/datasets/all.jsonl"
less "$RUN/quality_summary.json"
less "$RUN/dataset_examples.md"
python -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k:d[k] for k in ("call_count", "new_call_count", "totals", "new_totals")})' "$RUN/api_usage.json"
```

- `datasets/<register>.jsonl`과 `datasets/all.jsonl`에 최종 채택 쌍을 저장한다. 전체 완료 시 통합 파일은 1,300줄이다.
- `quality_summary.json`에 시드 원본·필터 후 수, register별 점수 통계와 컷오프, 단계별 통과·탈락 및 부족 원인을 기록한다. `quality_results/`에는 후보별 점수와 판정이 있다. API 응답 미수신은 탈락 판정과 따로 기록한다.
- `dataset_examples.md`에 register별 최종 채택 예시를 최대 3쌍씩 저장한다. `api_usage.json`은 가져온 호출과 이 run에서 새로 발생한 호출 및 토큰을 구분한다.

## 5. 후속 벡터 추출과 steering

이 단계는 데이터 구축 실행 범위 밖이다. 시작 전에 719에서 `nvidia-smi`로 드라이버를 확인하고, 호환되는 PyTorch wheel과 `requirements-stylevector.txt`를 설치한다. `hf download Qwen/Qwen3-8B`로 모델을 캐시에 다운로드한다. [PyTorch wheel 목록](https://pytorch.org/get-started/previous-versions/#v271), [Qwen3-8B 모델 카드](https://huggingface.co/Qwen/Qwen3-8B)

아래 `last-response`는 ACL 논문의 마지막 응답 토큰 설정을 적용한 참조 예시다. `mean-response`는 응답 토큰의 평균, `assistant-end`는 응답 뒤 Qwen assistant 종료 토큰의 활성화다. 같은 옵션을 추출·steering 양쪽에 사용한다. 참조 백엔드는 0부터 세는 decoder block 17의 출력을 읽고, 동일한 `content_prompt` 토큰을 두 응답 앞에 붙인 뒤 positive − negative 평균을 구한다. Steering은 프롬프트 이후 토큰 위치에 벡터를 더한다.

세 기존 입력 원문을 `/path/to/original_prompts.json`에 아래 구조로 준비한다. 값은 기존 입력을 그대로 옮기며 개행은 JSON에서 `\n`으로 표현한다.

```json
{
  "laundromat": "<Laundromat 원문>",
  "puppet_theater": "<Puppet Theater 원문>",
  "snowplow": "<Snowplow 원문>"
}
```

```bash
# 선택한 단일 RTX 3090. CUDA_VISIBLE_DEVICES로 가시 GPU를 재매핑할 수 있다.
BACKEND=(--reference-backend --token-position last-response --gpu 0)
"${FULL[@]}" extract "${BACKEND[@]}"
"${FULL[@]}" steer "${BACKEND[@]}" --existing-prompts /path/to/original_prompts.json
```

단일 GPU에서 메모리가 부족할 때는 `--gpu 0`을 `--shard`로 바꾸고 `CUDA_VISIBLE_DEVICES=0,1`로 두 GPU를 노출한다. 실행 시 bf16과 GPU 가시성을 검사한다. 레퍼런스의 greedy decoding, thinking 비활성화, `use_model_defaults=False`, 1,024 신규 토큰은 전 조건에서 같다.

## 6. 후속 steering 결과 확인

```bash
RUN=runs/continuous_style/stylevector/attribute_guided/ag-full-100
ls "$RUN" "$RUN/datasets" "$RUN/quality_results" "$RUN/vectors"
less "$RUN/comparison.md"
python -c 'import json, sys; print(json.load(open(sys.argv[1]))["totals"])' "$RUN/api_usage.json"
```

`datasets/<register>.jsonl`과 `quality_results/<register>.jsonl`에서 채택 쌍과 판정 이유를 확인한다. `vectors/`에는 13개 safetensors와 입력·추출 설정을 기록한 JSON이 저장된다. `test_prompts.json`에는 기존 입력 세 개와 별도로 준비한 새 입력 세 개가 들어간다. `results.json`·`comparison.md`에는 각 입력의 공통 α=0 baseline 한 개와 13개 register의 α=0.5·1.0 응답, 전체 텍스트, 신규 토큰 수(EOS 포함), 길이 제한으로 인한 잘림 여부가 기록된다. 과거 결과 파일과는 기존 프롬프트 ID별로 대조한다.
