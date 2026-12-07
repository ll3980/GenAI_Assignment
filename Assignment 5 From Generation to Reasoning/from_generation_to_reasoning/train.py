"""Rebuild Module 9 SFT, resume with REINFORCE, and evaluate both checkpoints."""

import argparse
import json
from pathlib import Path
import random
import statistics

import torch

from .data import select_questions
from .model import (
    ANSWER_BUDGET, BASE_MODEL, BASE_REVISION,
    continuation_log_probs, generate, load_policy, pad_sequences, period_exploration,
)
from .reward import format_ok, score_answer, sequence_reward


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def configure(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(args.device)


def select(args, tokenizer, split, count, offset=0):
    return select_questions(
        tokenizer, args.data_dir, split, args.seed, offset, count, args.max_prompt_tokens
    )


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def update(loss, optimizer, params):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()


def train_sft(args):
    device = configure(args)
    model, tokenizer = load_policy(args.base, device)
    rows = select(args, tokenizer, "train", args.examples)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    history = []
    order = random.Random(args.seed)
    model.train()
    for epoch in range(args.epochs):
        order.shuffle(rows)
        for bucket in batches(rows, args.batch_size * 8):
            bucket = sorted(bucket, key=lambda row: len(row.prompt))
            for group in batches(bucket, args.batch_size):
                ids, mask = pad_sequences(
                    [row.prompt for row in group], tokenizer.pad_token_id, device, left=True
                )
                answers, answer_mask = pad_sequences(
                    [row.answer for row in group], tokenizer.pad_token_id, device
                )
                log_probs = continuation_log_probs(model, ids, mask, answers, answer_mask, 1.0)
                loss = -log_probs.sum() / answer_mask.sum()
                update(loss, optimizer, params)
                history.append({"epoch": epoch + 1, "step": len(history) + 1, "loss": loss.item()})
                print(f"SFT step {len(history):03d}  loss {loss.item():.3f}", flush=True)
    model.save_pretrained(args.output, safe_serialization=True)
    save_json(args.output / "training.json", {
        "stage": "module9_sft", "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "examples": len(rows), "epochs": args.epochs, "seed": args.seed,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "max_prompt_tokens": args.max_prompt_tokens, "trainable_parameters": sum(p.numel() for p in params),
        "history": history,
    })


def train_rl(args):
    device = configure(args)
    model, tokenizer = load_policy(args.base, device, args.sft, trainable=True)
    sft_run = json.loads((args.sft / "training.json").read_text(encoding="utf-8"))
    if (sft_run["seed"], sft_run["max_prompt_tokens"]) != (args.seed, args.max_prompt_tokens):
        raise ValueError("Use the Module 9 checkpoint's seed and prompt limit to preserve the training split.")
    rows = select(args, tokenizer, "train", args.steps * args.prompts, offset=sft_run["examples"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    history = []
    # Keep dropout off so rollout and gradient passes use the same policy.
    for step, questions in enumerate(batches(rows, args.prompts), 1):
        repeated = [row for row in questions for _ in range(args.samples)]
        strength = args.exploration_bias * (args.steps - step) / max(1, args.steps - 1)
        exploration = period_exploration(
            tokenizer, max(len(row.prompt) for row in questions), strength
        )
        rollout = generate(
            model, tokenizer, [row.prompt for row in repeated],
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            exploration=exploration,
        )
        rewards = torch.tensor([
            sequence_reward(text, stopped, row.references)
            for text, stopped, row in zip(rollout.texts, rollout.stopped, repeated, strict=True)
        ], dtype=torch.float32, device=device).view(len(questions), args.samples)
        # Each rollout is compared with the mean reward of the other rollouts for its prompt.
        baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (args.samples - 1)
        advantages = (rewards - baseline).flatten()
        log_probs = continuation_log_probs(
            model, rollout.prompt_ids, rollout.prompt_mask,
            rollout.continuation_ids, rollout.continuation_mask, args.temperature,
            exploration=exploration,
        )
        loss = -(advantages * log_probs.sum(dim=1)).mean()
        update(loss, optimizer, params)
        matches = sum(format_ok(text, stopped) for text, stopped in zip(rollout.texts, rollout.stopped))
        record = {
            "step": step, "loss": loss.item(), "mean_reward": rewards.mean().item(),
            "format_matches": matches, "rollouts": len(repeated), "exploration_bias": strength,
            "nonzero_advantages": int(advantages.ne(0).sum()),
        }
        history.append(record)
        print(
            f"RL step {step:03d}  reward {record['mean_reward']:.3f}"
            f"  format {matches}/{len(repeated)}",
            flush=True,
        )
    model.save_pretrained(args.output, safe_serialization=True)
    save_json(args.output / "training.json", {
        "stage": "assignment5_reinforce", "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "sft_directory": args.sft.name, "steps": args.steps, "seed": args.seed,
        "prompts_per_step": args.prompts, "samples_per_prompt": args.samples,
        "temperature": args.temperature, "learning_rate": args.lr,
        "exploration_bias": args.exploration_bias,
        "max_new_tokens": args.max_new_tokens, "max_prompt_tokens": args.max_prompt_tokens,
        "history": history,
    })


def evaluate(args):
    device = configure(args)
    details = {}
    rows = None
    for name, adapter in (("module9_sft", args.sft), ("assignment5_rl", args.rl)):
        model, tokenizer = load_policy(args.base, device, adapter)
        if rows is None:
            rows = select(args, tokenizer, "dev", args.examples)
        predictions = []
        for group in batches(rows, args.batch_size):
            rollout = generate(
                model, tokenizer, [row.prompt for row in group], max_new_tokens=args.max_new_tokens
            )
            for text, stopped, row in zip(rollout.texts, rollout.stopped, group, strict=True):
                exact, f1 = score_answer(text, row.references)
                predictions.append({
                    "id": row.id, "question": row.question, "references": row.references,
                    "generated_text": text, "ended_with_eos": stopped,
                    "format_ok": format_ok(text, stopped), "exact_match": exact, "f1": f1,
                })
        details[name] = {
            "format_matches": sum(row["format_ok"] for row in predictions),
            "format_rate": statistics.mean(float(row["format_ok"]) for row in predictions),
            "exact_match": statistics.mean(row["exact_match"] for row in predictions),
            "token_f1": statistics.mean(row["f1"] for row in predictions),
            "eos_rate": statistics.mean(float(row["ended_with_eos"]) for row in predictions),
            "predictions": predictions,
        }
        print(name, {k: v for k, v in details[name].items() if k != "predictions"}, flush=True)
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {
        "dataset": "SQuAD 1.1 development split", "seed": args.seed,
        "examples": len(rows), "decoding": "greedy", "max_new_tokens": args.max_new_tokens,
        "max_prompt_tokens": args.max_prompt_tokens, "models": details,
    })


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--base", help="Local copy of the pinned GPT-2 snapshot")
    shared.add_argument("--data-dir", type=Path, default=Path("data/squad"))
    shared.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    shared.add_argument("--threads", type=positive, default=6)
    shared.add_argument("--seed", type=int, default=42)
    shared.add_argument("--max-prompt-tokens", type=positive, default=240)
    modes = command.add_subparsers(dest="command", required=True)
    sft = modes.add_parser("sft", parents=[shared], help="Rebuild the Module 9 QA checkpoint")
    sft.add_argument("--examples", type=positive, default=200)
    sft.add_argument("--epochs", type=positive, default=2)
    sft.add_argument("--batch-size", type=positive, default=8)
    sft.add_argument("--lr", type=float, default=5e-4)
    sft.add_argument("--output", type=Path, default=Path("artifacts/module9-sft"))
    sft.set_defaults(run=train_sft)
    rl = modes.add_parser("rl", parents=[shared], help="Continue the SFT policy with REINFORCE")
    rl.add_argument("--sft", type=Path, default=Path("artifacts/module9-sft"))
    rl.add_argument("--steps", type=positive, default=48)
    rl.add_argument("--prompts", type=positive, default=2)
    rl.add_argument("--samples", type=positive, default=4)
    rl.add_argument("--max-new-tokens", type=positive, default=ANSWER_BUDGET)
    rl.add_argument("--temperature", type=float, default=1.10)
    rl.add_argument("--exploration-bias", type=float, default=7.0)
    rl.add_argument("--lr", type=float, default=2e-4)
    rl.add_argument("--output", type=Path, default=Path("artifacts/assignment5-rl"))
    rl.set_defaults(run=train_rl)
    eval_cmd = modes.add_parser("evaluate", parents=[shared], help="Compare both policies")
    eval_cmd.add_argument("--sft", type=Path, default=Path("artifacts/module9-sft"))
    eval_cmd.add_argument("--rl", type=Path, default=Path("artifacts/assignment5-rl"))
    eval_cmd.add_argument("--examples", type=positive, default=64)
    eval_cmd.add_argument("--batch-size", type=positive, default=8)
    eval_cmd.add_argument("--max-new-tokens", type=positive, default=ANSWER_BUDGET)
    eval_cmd.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    eval_cmd.set_defaults(run=evaluate)
    return command


if __name__ == "__main__":
    command = parser()
    args = command.parse_args()
    if args.command == "rl" and (
        args.samples < 2 or args.temperature <= 0 or args.exploration_bias < 0
    ):
        command.error("RL needs at least two samples, positive temperature, and nonnegative bias.")
    args.run(args)
