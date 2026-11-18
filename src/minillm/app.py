"""M2.4 — Chat demo: a local web UI for our chat model.

Run:  python -m minillm.app                                   (loads checkpoints/dpo/ckpt.pt)
      python -m minillm.app --ckpt=checkpoints/sft/ckpt.pt    (any SFT/DPO checkpoint)
Then open http://127.0.0.1:7860. Local only (no public share link); Gradio's usage analytics are turned off.

Each turn re-encodes the whole conversation with the chat template and generates until <|end|>. No KV cache
yet, so every new token re-reads the full context: fine for a 124M demo, too slow for long chats (Phase 4).
"""

import argparse

import gradio as gr

from minillm.chat import get_chat_tokenizer, load_chat_model, reply
from minillm.utils import get_device


def text_of(content):
    """Gradio gives a message's content as a string, or as a list of parts like {"type": "text", "text": ...}."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/dpo/ckpt.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    args = p.parse_args(argv)

    device = get_device() if args.device == "auto" else args.device
    model, stage = load_chat_model(args.ckpt, device)
    model.eval()
    enc = get_chat_tokenizer()

    def respond(message, history):
        messages = [{"role": m["role"], "content": text_of(m["content"])}
                    for m in history if m.get("role") in ("user", "assistant")]
        messages.append({"role": "user", "content": text_of(message)})
        text, ended = reply(model, enc, messages, args.max_new_tokens, args.temperature, args.top_k)
        return text if ended else text + " [...]"  # [...] = cut off at max_new_tokens

    note = " (base model: it was never fine-tuned to chat, expect rambling)" if stage == "base" else ""
    gr.ChatInterface(
        respond,
        title="minillm chat",
        description=f"Our {model.num_params() / 1e6:.0f}M-parameter model, {stage.upper()} checkpoint `{args.ckpt}`{note}. "
                    "Small model: expect simple, often wrong answers.",
        examples=["What is the capital of France?", "Give me three tips for staying healthy."],
        analytics_enabled=False,
    ).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
