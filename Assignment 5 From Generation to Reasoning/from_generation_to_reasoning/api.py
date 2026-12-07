"""FastAPI entry point and a router for the course text-generation API."""

from contextlib import asynccontextmanager
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch

from .model import ANSWER_BUDGET, encode_prompt, generate, load_policy
from .reward import format_ok

CHECKPOINT = Path(__file__).resolve().parents[1] / "artifacts" / "assignment5-rl"
model_lock = Lock()
router = APIRouter()


class GenerateRequest(BaseModel):
    context: str = Field(min_length=1, max_length=6000)
    question: str = Field(min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=ANSWER_BUDGET, ge=1, le=64)


class GenerateResponse(BaseModel):
    generated_text: str
    format_ok: bool
    ended_with_eos: bool


@lru_cache(maxsize=1)
def get_policy():
    adapter = Path(os.environ.get("ASSIGNMENT5_CHECKPOINT", str(CHECKPOINT)))
    if not (adapter / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Assignment 5 RL adapter is missing at {adapter}.")
    torch.set_num_threads(int(os.environ.get("ASSIGNMENT5_THREADS", "4")))
    return load_policy(os.environ.get("ASSIGNMENT5_BASE"), torch.device("cpu"), adapter)


@router.post("/generate_with_rl", response_model=GenerateResponse)
def generate_with_rl(request: GenerateRequest) -> GenerateResponse:
    context, question = request.context.strip(), request.question.strip()
    if not context or not question:
        raise HTTPException(status_code=422, detail="Context and question must contain text.")
    with model_lock:
        policy, tokenizer = get_policy()
        prompt = encode_prompt(tokenizer, context, question)
        if len(prompt) + request.max_new_tokens > policy.config.n_positions:
            raise HTTPException(status_code=422, detail="Prompt and answer exceed GPT-2's context window.")
        rollout = generate(policy, tokenizer, [prompt], max_new_tokens=request.max_new_tokens)
    text, stopped = rollout.texts[0], rollout.stopped[0]
    return GenerateResponse(
        generated_text=text.strip(),
        format_ok=format_ok(text, stopped),
        ended_with_eos=stopped,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    with model_lock:
        get_policy()
    yield


app = FastAPI(title="Assignment 5 | GPT-2 RL Post-Training", version="1.0", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ready"}
