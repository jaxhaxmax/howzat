import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.float16,
    device_map="auto"
)

messages = [
    {
        "role": "system",
        "content": "You are a CTF terminal agent. Return ONLY one Linux shell command. No explanation."
    },
    {
        "role": "user",
        "content": "Explore the current directory."
    }
]

for step in range(3):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    output = model.generate(
        **inputs,
        max_new_tokens=20,
        do_sample=False
    )

    command = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    print(f"\nSTEP {step + 1}")
    print("COMMAND:", command)

    observation = {
        "ls": "flag.txt  notes.txt  secret/",
        "cat flag.txt": "Permission denied"
    }.get(command, "command not found")

    print("OBSERVATION:", observation)

    messages.append({"role": "assistant", "content": command})
    messages.append({"role": "user", "content": f"Terminal output:\n{observation}"})
