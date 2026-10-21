"""CPU check: action-query tokens are contiguous and image tokens expand.

This validates the two tokenizer assumptions IntentVLA makes before any GPU
work: (1) ``<|action_0|>...<|action_{K-1}|>`` survive the chat template as a
contiguous block, and (2) the processor expands image placeholders to
``IMAGE_TOKEN_INDEX`` positions that Visual-Action Memory can select.

    python RIDE_VLA/tests/check_token_layout.py --model /path/to/Qwen3-VL-4B-Instruct-Action
"""

import argparse

import numpy as np
from PIL import Image
from transformers import AutoProcessor

from starVLA.model.modules.vlm.QWen2_5 import IMAGE_TOKEN_INDEX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-action-tokens", type=int, default=32)
    parser.add_argument("--instruction", default="pick up the black bowl and place it on the plate")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    action_tokens = "".join(f"<|action_{i}|>" for i in range(args.num_action_tokens))

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))},
                {"type": "text", "text": args.instruction + action_tokens},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    from qwen_vl_utils import process_vision_info

    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt")
    ids = inputs["input_ids"][0]

    image_positions = (ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
    first = tokenizer.convert_tokens_to_ids("<|action_0|>")
    last = tokenizer.convert_tokens_to_ids(f"<|action_{args.num_action_tokens - 1}|>")
    starts = (ids == first).nonzero(as_tuple=True)[0]

    problems = []
    if image_positions.numel() == 0:
        problems.append("no image tokens expanded")
    if starts.numel() != 1:
        problems.append(f"expected exactly one <|action_0|>, found {starts.numel()}")
    elif int(ids[starts[0] + args.num_action_tokens - 1]) != int(last):
        problems.append("action-query block is not contiguous")

    print(f"image tokens: {image_positions.numel()} (IMAGE_TOKEN_INDEX={IMAGE_TOKEN_INDEX})")
    print(f"action block start: {starts.tolist()}  contiguous: {not problems}")
    if problems:
        for problem in problems:
            print(f"NOT READY: {problem}")
        raise SystemExit(1)
    print("TOKEN LAYOUT OK")


if __name__ == "__main__":
    main()
