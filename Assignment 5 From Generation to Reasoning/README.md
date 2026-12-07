# Assignment 5 · From Generation to Reasoning

**Liuyang Li · Applied Generative AI**

This project reconstructs the Module 9 question-answering checkpoint and continues its training with reinforcement learning. The target is a non-empty, single-line answer ending in one period and followed by the end-of-sequence token (EOS).

## Run the API

Start the Compose service from the directory containing `Dockerfile` and `compose.yaml`.

```bash
docker compose up --build
```

The first build downloads the public GPT-2 weights. The trained Assignment 5 adapter ships with this project, and inference runs on CPU without credentials or an external inference service. Swagger UI opens at [http://localhost:8000/docs](http://localhost:8000/docs).

```bash
curl --fail http://localhost:8000/health
curl --fail -X POST http://localhost:8000/generate_with_rl \
  -H 'Content-Type: application/json' \
  -d '{"context":"Paris is the capital of France. Rome is the capital of Italy.","question":"What is the capital of France?","max_new_tokens":24}'
```

The response has `generated_text`, `format_ok` and `ended_with_eos` fields. `generated_text` is the decoded continuation, with surrounding whitespace trimmed. A small token budget can stop generation before EOS and cause the format check to fail.

The HTTP smoke test ran the packaged checkpoint through the Uvicorn service on CPU. The example returned HTTP 200 and this response.

```json
{"generated_text":"Paris.","format_ok":true,"ended_with_eos":true}
```

For the existing course FastAPI app, place the `from_generation_to_reasoning` Python package on the app's import path and include its router after creating `app`. Its default checkpoint path is `artifacts/assignment5-rl` beside the package directory. Set `ASSIGNMENT5_CHECKPOINT` to use another path.

```python
from from_generation_to_reasoning.api import router as assignment5_router

app.include_router(assignment5_router)
```

## Reproduce the training

Use Python 3.12. The first example installs the CPU PyTorch wheel for Linux. On a machine with a CUDA-enabled PyTorch installation, the training command selects CUDA automatically.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements.txt

python -m from_generation_to_reasoning.train sft
python -m from_generation_to_reasoning.train rl
python -m from_generation_to_reasoning.train evaluate
```

The commands download a pinned GPT-2 revision and the public SQuAD 1.1 splits. They accept `--base PATH` and `--data-dir PATH` to reuse local copies. Use `python -m from_generation_to_reasoning.train rl --help` for the rollout controls. To run the same server directly, use `python -m uvicorn from_generation_to_reasoning.api:app --port 8000`.

### Stage 1 · Reconstruct Module 9

The course Practical 2 pairs GPT-2 small with SQuAD 1.1 and uses the prompt `Context: …\nQuestion: …\nAnswer:`. I used the same task and prompt with rank-8 LoRA on GPT-2 attention and MLP projections. The quick run used 200 examples, two epochs and seed 42. Supervision applies only to answer tokens through EOS. The resulting weights are saved in `artifacts/module9-sft`.

### Stage 2 · Reinforcement learning

Each rollout samples tokens from GPT-2 until EOS or the token budget. Let **C** be 1 when the decoded output meets the format and 0 otherwise. Let **F1** be the best normalized token overlap with the reference answers. The terminal reward is **F1 + C × (1 + F1)**.

REINFORCE subtracts the mean reward of the other samples for the same prompt, then weights the log probability of the sampled continuation by that advantage. The exploration policy initially raises the scores for sampling a period after text and for sampling EOS after a period. The bonus decreases linearly to zero and is included when recomputing rollout log probabilities. Evaluation and API inference use greedy decoding from the learned weights. The post-trained weights are saved in `artifacts/assignment5-rl`.

### Evaluation and evidence

Both checkpoints use the same randomly selected SQuAD development questions and the same greedy decoding budget. The supervised and RL stages use separate SQuAD training questions. Format pass rate measures the complete decoded response, including whether generation reached EOS. Exact match and token F1 measure answer content after SQuAD normalization.

| Checkpoint | Format pass rate | Exact match | Token F1 |
| --- | ---: | ---: | ---: |
| Module 9 supervised | 1/64 (1.6%) | 43.8% | 53.5% |
| Assignment 5 REINFORCE | 55/64 (85.9%) | 34.4% | 51.9% |

`artifacts/evaluation.json` includes the individual predictions. The two checkpoint directories contain training settings and logs. The PDF contains the method, results and worked theory answers.