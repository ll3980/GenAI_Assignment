"""GPT-2 loading, question prompts, and continuation token handling."""

from dataclasses import dataclass

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor

BASE_MODEL = "openai-community/gpt2"
BASE_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]
MAX_TRAIN_TOKENS = 384
ANSWER_BUDGET = 24


def download_base(destination=None):
    return snapshot_download(
        BASE_MODEL,
        revision=BASE_REVISION,
        allow_patterns=MODEL_FILES,
        local_dir=destination,
    )


def load_policy(base, device, adapter=None, *, trainable=False):
    source = base or download_base()
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    core = AutoModelForCausalLM.from_pretrained(source, use_safetensors=True)
    if adapter is None:
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["c_attn", "c_proj"],
            fan_in_fan_out=True,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(core, config)
        model.peft_config["default"].base_model_name_or_path = BASE_MODEL
        model.peft_config["default"].revision = BASE_REVISION
    else:
        model = PeftModel.from_pretrained(core, adapter, is_trainable=trainable)
    return model.to(device).eval(), tokenizer


def encode_prompt(tokenizer, context, question):
    text = f"Context: {context}\nQuestion: {question}\nAnswer:"
    return tokenizer.encode(text, add_special_tokens=False, verbose=False)


def pad_sequences(sequences, pad_id, device, *, left=False):
    width = max(map(len, sequences))
    tokens = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        start = width - len(sequence) if left else 0
        end = start + len(sequence)
        tokens[row, start:end] = torch.as_tensor(sequence, dtype=torch.long)
        mask[row, start:end] = True
    return tokens.to(device), mask.to(device)


@dataclass
class Rollouts:
    prompt_ids: torch.Tensor
    prompt_mask: torch.Tensor
    continuation_ids: torch.Tensor
    continuation_mask: torch.Tensor
    texts: list[str]
    stopped: list[bool]


class PeriodExploration(LogitsProcessor):
    """Raise the odds of trying a period or stopping after one during RL."""

    def __init__(self, prompt_width, period_id, eos_id, strength):
        self.prompt_width = prompt_width
        self.period_id = period_id
        self.eos_id = eos_id
        self.strength = strength

    def adjust_scores(self, previous, scores):
        after_period = previous.eq(self.period_id)
        after_answer = previous.ne(self.eos_id) & ~after_period
        scores[:, self.period_id] += self.strength * after_answer
        scores[:, self.eos_id] += self.strength * after_period
        return scores

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_width:
            return scores
        return self.adjust_scores(input_ids[:, -1], scores)


def period_exploration(tokenizer, prompt_width, strength):
    period_id, = tokenizer.encode(".", add_special_tokens=False)
    return PeriodExploration(prompt_width, period_id, tokenizer.eos_token_id, strength)


@torch.no_grad()
def generate(
    model, tokenizer, prompts, *, max_new_tokens=ANSWER_BUDGET, temperature=None, exploration=None
):
    prompt_ids, prompt_mask = pad_sequences(
        prompts, tokenizer.pad_token_id, model.device, left=True
    )
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=temperature is not None,
        temperature=temperature if temperature is not None else 1.0,
        top_k=0 if temperature is not None else 50,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    output = model.generate(
        input_ids=prompt_ids, attention_mask=prompt_mask.long(), generation_config=config,
        logits_processor=[exploration] if exploration is not None else None,
    )
    continuation_ids = output[:, prompt_ids.shape[1]:]
    eos = continuation_ids.eq(tokenizer.eos_token_id)
    # Include the first EOS in the action sequence. Subsequent EOS tokens are padding.
    eos_before = eos.long().cumsum(dim=1) - eos.long()
    continuation_mask = eos_before.eq(0)
    texts = tokenizer.batch_decode(
        continuation_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return Rollouts(
        prompt_ids, prompt_mask, continuation_ids, continuation_mask,
        texts, eos.any(dim=1).tolist(),
    )


def continuation_log_probs(
    model, prompt_ids, prompt_mask, answer_ids, answer_mask, temperature, *, exploration=None
):
    """Return log probabilities of continuation actions, with zero on padding."""
    input_ids = torch.cat((prompt_ids, answer_ids), dim=1)
    attention_mask = torch.cat((prompt_mask, answer_mask), dim=1)
    position_ids = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
    core = model.get_base_model()
    hidden = core.transformer(
        input_ids=input_ids,
        attention_mask=attention_mask.long(),
        position_ids=position_ids,
        use_cache=False,
    ).last_hidden_state
    prediction_states = hidden[:, prompt_ids.shape[1] - 1:-1]
    # Project only the positions that predict real answer tokens.
    logits = core.lm_head(prediction_states[answer_mask]).float()
    if exploration is not None:
        previous = torch.nn.functional.pad(answer_ids[:, :-1], (1, 0), value=exploration.eos_id)
        logits = exploration.adjust_scores(previous[answer_mask], logits)
    targets = answer_ids[answer_mask]
    scores = torch.nn.functional.log_softmax(logits / temperature, dim=-1)
    log_probs = scores.gather(1, targets.unsqueeze(1)).squeeze(1)
    return torch.zeros_like(answer_ids, dtype=torch.float32).masked_scatter(
        answer_mask, log_probs
    )
