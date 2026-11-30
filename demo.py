"""Generate text with a full Ouro or RLD checkpoint."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint directory or Hugging Face repository")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device in the current allocation")
    parser.add_argument("--prompt", default="Question: What is 9 + 3 × 6?\nAnswer:", help="Prompt text (defaults to an arithmetic example)")
    parser.add_argument("--num-steps", type=int, default=8, help="Recurrent steps per token")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=dtype, total_ut_steps=args.num_steps,
        early_exit_step=None, early_exit_threshold=1.0,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Input prompt: {args.prompt}")
    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs, max_new_tokens=4, do_sample=False,
            use_cache=True, pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output_ids[0, inputs.input_ids.shape[1]:]
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
