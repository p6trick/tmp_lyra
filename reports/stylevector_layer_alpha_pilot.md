# StyleVector Layer–Alpha Pilot · 719 실행 가이드

Story, Poem, Rap, Movie Script의 기존 100쌍씩을 사용한다. 대상 Layer는 12·17·23·29·35, α는 0·0.5·1.0·1.5다. `la-smoke-1024`의 Validation 프롬프트 한 개를 그대로 사용한다. Qwen3-8B bfloat16, Greedy, thinking off, `use_model_defaults=False`, 최대 신규 1,024토큰도 그대로 유지한다.

`la-smoke-1024`의 벡터는 register당 2쌍에서 추출됐으므로 이번 파일럿에서는 네 register 모두 다시 추출한다. 총 400쌍의 Positive·Negative에 대해 800회 forward를 수행하며, 한 번의 forward에서 다섯 블록의 출력을 함께 캡처한다. 벡터 20개가 생성된다. 고정된 프롬프트와 실제 모델·생성 설정이 맞으면 기존 baseline 1개를 복사한다. 기존 Story·Poem 응답은 추출 조건이 달라 이번 파일럿에서 다시 생성한다.

## 실행

719에서 이미 구성한 `lyra` 가상환경과 Qwen 캐시를 그대로 사용한다. 아래를 한 줄씩 실행한다. `validate-evaluate`에 신규 Luna 호출이 필요할 때 `OPENAI_API_KEY`가 필요하다. `prompts` 단계는 이전 프롬프트를 확인하고 복사하므로 호출이 없다.

```bash
cd /hdd2/Six/Lyra/lyra
source "$HOME/.virtualenvs/lyra/bin/activate"

python -m lyra.stylevector --run-id la-pilot-01 sweep --pilot-from la-smoke-1024 prompts
python -m lyra.stylevector --run-id la-pilot-01 sweep --pilot-from la-smoke-1024 activations --gpu 0
python -m lyra.stylevector --run-id la-pilot-01 sweep --pilot-from la-smoke-1024 vectors
python -m lyra.stylevector --run-id la-pilot-01 sweep --pilot-from la-smoke-1024 validate-generate --replica-gpus 0 1
python -m lyra.stylevector --run-id la-pilot-01 sweep --pilot-from la-smoke-1024 validate-evaluate
python -m lyra.stylevector --run-id la-pilot-01 sweep --pilot-from la-smoke-1024 report
```

생성 결과 61개와 평가 슬롯 64개를 확인한다. α=0의 텍스트는 공통으로 사용하고 평가만 각 register에 대해 따로 진행한다. 이전 Luna 요청과 완전히 같은 입력은 기존 캐시를 재사용할 수 있다. GPU 메모리가 부족하면 해당 단계의 `--gpu 0` 또는 `--replica-gpus 0 1` 대신 `--shard`를 사용한다. 중단된 단계는 같은 run ID로 다시 실행한다.

## 결과 확인

```bash
RUN=runs/continuous_style/stylevector/layer_alpha/la-pilot-01
wc -l "$RUN/generations/validation/results.jsonl" "$RUN/evaluation/validation/scores.jsonl"
less "$RUN/reports/qualitative_pilot.md"
```

- `generations/validation/results.jsonl`은 응답 전문, 토큰 수, 종료 이유, 잘림 여부, hook 횟수와 norm 측정치를 담는다. `generation_reuse.json`에는 복사한 기존 응답 ID가 남는다.
- `evaluation/validation/scores.jsonl`은 기존과 동일한 Luna 평가 3개 항목 및 동일 가중치 종합점수다. `reports/pilot_scores.json`은 Layer·α별 점수와 baseline 대비 변화를 담는다.
- `reports/vector_norms.jsonl`에는 20개의 원본 벡터 L2 norm을 저장한다. `reports/activation_norms.jsonl`에는 실제 hook이 적용된 decode 토큰의 개입 전 activation norm, `‖αv‖₂`, 실제 dtype으로 변환된 개입 벡터 norm, 그리고 각 토큰 기준 `‖개입 벡터‖₂ / ‖개입 전 activation‖₂`의 요약을 담는다. Prefill과 baseline에는 개입이 없으며 해당 값은 비워 둔다. norm은 계측에만 사용한다.
- `reports/heatmaps/`와 `reports/alpha_sensitivity/`에는 네 register 각각의 그래프가 있다. α 민감도 그래프에는 다섯 Layer가 모두 포함된다. `reports/qualitative_pilot.md`에는 공통 프롬프트, baseline, 모든 응답 전문과 register별 관찰 항목이 있다.
- `config.json`, `pilot_inputs.json`, `api_usage.json`, `logs/stages.jsonl`은 설정, 재사용 근거, API 사용량과 실행 로그다.

이 파일럿은 공통 프롬프트 한 개를 비교한다. 결과는 이 사례에서의 Layer·α 변화로 해석한다.
