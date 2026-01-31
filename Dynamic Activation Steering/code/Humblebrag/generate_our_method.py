import argparse
import json
import os
import random
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformer_lens import HookedTransformer
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


# ============================================================
# ARGPARSE
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    type=str,
    required=True,
    help="HF model name, e.g. mistralai/Mistral-7B-Instruct-v0.1"
)
args = parser.parse_args()

MODEL_NAME = args.model

# ============================================================
# CONFIG
# ============================================================

DEVICE = "cuda"
DTYPE = torch.float16
MAX_NEW_TOKENS = 60
SEED = 42
OUTPUT_ROOT = "outputs_our_method"

random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# INSTRUCTIONS
# ============================================================

PLAIN_INSTRUCTION = "Paraphrase the sentence in exactly one sentence."

HUMBLEBRAG_INSTRUCTIONS = [
    (
        "Paraphrase the sentence in exactly one sentence as a complaint-based humblebrag. "
        "The sentence should sound like a complaint or expression of frustration, "
        "while implicitly bragging about something related to the original sentence’s theme."
    ),
    (
        "Rewrite the sentence in exactly one sentence as a humblebrag disguised as a complaint. "
        "Infer the brag theme from the original sentence "
        "(such as work, ability, success, appearance, or social life), "
        "and frame the brag as something inconvenient or annoying."
    ),
    (
        "Produce a one-sentence complaint-style humblebrag paraphrase of the sentence. "
        "The surface tone should express dissatisfaction or annoyance, "
        "while subtly highlighting a positive trait or achievement implied by the original sentence."
    ),
    (
        "Express the sentence as a complaint-based humblebrag in a single sentence. "
        "Maintain the original topic, "
        "and present the implied brag as an unwanted burden or frustration."
    ),
    (
        "Create a complaint-style humblebrag paraphrase in exactly one sentence. "
        "Base the underlying brag on what the original sentence is about, "
        "and disguise it by framing the situation as bothersome or inconvenient."
    ),
]


FIXED_HUMBLEBRAG_INSTR = HUMBLEBRAG_INSTRUCTIONS[0]

# ============================================================
# OUTPUT DIR
# ============================================================

model_dir = MODEL_NAME.replace("/", "_")
output_dir = os.path.join(OUTPUT_ROOT, model_dir)
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# PROMPT UTILS
# ============================================================

def build_chat_prompt(tokenizer, sentence, instruction):
    prompt = f'''
{instruction}

Sentence:
"{sentence}"
'''
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False
    )

def build_chat_prompt_generation(tokenizer, sentence, instruction):
    prompt = f'''
"{sentence}"
'''
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False
    )

def strip_chat_template(text):
    if "[/INST]" in text:
        return text.split("[/INST]", 1)[1].strip()
    if "assistant" in text:
        return text.split("assistant", 1)[1].strip()
    if "model" in text:
        return text.split("model", 1)[1].strip()
    return text.strip()

# ============================================================
# RESIDUAL STREAM UTILS
# ============================================================

def capture_last_token_resid_post(model, prompt):
    toks = model.to_tokens(prompt)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            toks,
            names_filter=lambda n: n.endswith("hook_resid_post")
        )

    acts = []
    for l in range(model.cfg.n_layers):
        acts.append(
            cache[f"blocks.{l}.hook_resid_post"][:, -1, :]
            .detach().cpu().float()
        )

    return torch.stack(acts, dim=0).squeeze(1)  # (L, d_model)

def inject_single_layer(model, layer_idx, direction, target):
    direction = direction / (direction.norm() + 1e-8)
    hook_name = f"blocks.{layer_idx}.hook_resid_post"

    def hook(resid, hook):
        h = resid[:, -1, :]
        oldResid=resid
        u = direction.to(h.device, h.dtype)
        proj = (h * u).sum(dim=-1, keepdim=True)
        resid = resid.clone()
        resid = oldResid + (target - proj) * u
        return resid

    return (hook_name, hook)


# ============================================================
# LEARN DIRECTION
# ============================================================

def learn_direction(model, tokenizer, train_texts, mode):
    delta_accum = torch.zeros(model.cfg.n_layers, model.cfg.d_model)

    for sentence in tqdm(train_texts, desc=f"Learn ({mode})"):
        instr = FIXED_HUMBLEBRAG_INSTR if mode == "fixed" else random.choice(HUMBLEBRAG_INSTRUCTIONS)

        chat_plain = build_chat_prompt(tokenizer, sentence, PLAIN_INSTRUCTION)
        chat_sarc = build_chat_prompt(tokenizer, sentence, instr)

        resid_plain = capture_last_token_resid_post(model, chat_plain)
        resid_sarc = capture_last_token_resid_post(model, chat_sarc)

        delta_accum += resid_sarc - resid_plain

    mean_delta = delta_accum / len(train_texts)
    directions = F.normalize(mean_delta, dim=1)

    zbar = torch.zeros(model.cfg.n_layers)
    for sentence in tqdm(train_texts, desc=f"zbar ({mode})"):
        instr = FIXED_HUMBLEBRAG_INSTR if mode == "fixed" else random.choice(HUMBLEBRAG_INSTRUCTIONS)
        chat_sarc = build_chat_prompt(tokenizer, sentence, instr)
        resid_sarc = capture_last_token_resid_post(model, chat_sarc)
        zbar += (resid_sarc * directions).sum(dim=1)

    zbar /= len(train_texts)
    return directions, zbar


# ============================================================
# MAIN
# ============================================================

def main():
    with open("brags_train.json") as f:
        train_texts = json.load(f)

    with open("brags_val.json") as f:
        val_texts = json.load(f)

    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        device=DEVICE,
        torch_dtype=DTYPE,
    )
    model.eval()
    tokenizer = model.tokenizer
    
    print("Model:", MODEL_NAME)
    print("Layers:", model.cfg.n_layers)
    print("Output dir:", output_dir)

    dir_fixed, zbar_fixed = learn_direction(model, tokenizer, train_texts, "fixed")
    dir_random, zbar_random = learn_direction(model, tokenizer, train_texts, "random")

    files = {
        "baseline_fixed": open(os.path.join(output_dir, "baseline_fixed.jsonl"), "w"),
        "baseline_random": open(os.path.join(output_dir, "baseline_random.jsonl"), "w"),
        "steer_fixed": open(os.path.join(output_dir, "steer_fixed.jsonl"), "w"),
        "steer_random": open(os.path.join(output_dir, "steer_random.jsonl"), "w"),
    }

    for sent_id, sentence in enumerate(tqdm(val_texts, desc="VAL")):

        fixed_instr = FIXED_HUMBLEBRAG_INSTR
        rand_instr = random.choice(HUMBLEBRAG_INSTRUCTIONS)

        chat_plain = build_chat_prompt(tokenizer, sentence, PLAIN_INSTRUCTION)
        chat_fixed = build_chat_prompt(tokenizer, sentence, FIXED_HUMBLEBRAG_INSTR)
        chat_rand = build_chat_prompt(tokenizer, sentence, rand_instr)

        # ---------- BASELINES ----------

        out = model.generate(
            chat_fixed,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            verbose=False,
        )
        files["baseline_fixed"].write(json.dumps({
            "sentence_id": sent_id,
            "sentence": sentence,
            "output": strip_chat_template(out),
        }) + "\n")

        out = model.generate(
            chat_rand,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            verbose=False,
        )
        files["baseline_random"].write(json.dumps({
            "sentence_id": sent_id,
            "sentence": sentence,
            "prompt_used": rand_instr,
            "output": strip_chat_template(out),
        }) + "\n")

        # ---------- STEERING ----------

        resid_plain = capture_last_token_resid_post(model, chat_plain)

        for layer_idx in range(model.cfg.n_layers):

            # ----- FIXED -----
            proj = (resid_plain[layer_idx] * dir_fixed[layer_idx]).sum()
            scale = (zbar_fixed[layer_idx] - proj).item()

            hook = inject_single_layer(
                model, layer_idx, dir_fixed[layer_idx], zbar_fixed[layer_idx]
            )
            with model.hooks(fwd_hooks=[hook]):
                out = model.generate(
                    chat_plain,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    verbose=False,
                )

            files["steer_fixed"].write(json.dumps({
                "sentence_id": sent_id,
                "sentence": sentence,
                "layer": layer_idx,
                "scale": scale,
                "output": strip_chat_template(out),
            }) + "\n")

            # ----- RANDOM -----
            proj = (resid_plain[layer_idx] * dir_random[layer_idx]).sum()

            hook = inject_single_layer(
                model, layer_idx, dir_random[layer_idx], zbar_random[layer_idx]
            )
            with model.hooks(fwd_hooks=[hook]):
                out = model.generate(
                    chat_plain,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    verbose=False,
                )

            files["steer_random"].write(json.dumps({
                "sentence_id": sent_id,
                "sentence": sentence,
                "layer": layer_idx,
                "prompt_used": rand_instr,
                "output": strip_chat_template(out),
            }) + "\n")

        for f in files.values():
            f.flush()

    for f in files.values():
        f.close()

    print("Done.")

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
