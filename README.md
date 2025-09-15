# Qwen2-VL-2B-Instruct Fine-Tuning for Vietnamese Receipt Summarization

## Overview

This project fine-tunes the [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) vision-language model to summarize Vietnamese receipts. The model takes an image of a receipt and generates a concise natural language description in Vietnamese. Fine-tuning is performed using LoRA (Low-Rank Adaptation) and the [Unsloth](https://github.com/unslothai/unsloth) library for efficient training.

## Features

- Vision-language fine-tuning with Qwen2-VL-2B-Instruct.
- LoRA-based parameter-efficient training.
- Training on the [Viet-Receipt-VQA](https://huggingface.co/datasets/5CD-AI/Viet-Receipt-VQA) dataset.
- Summarization of receipt images into descriptive sentences.

## Installation

Install the required dependencies:

```bash
pip install unsloth
pip install trl
pip install -U transformers
pip install -U datasets
```

## Model Setup

Load the base model and tokenizer:

```python
from unsloth import FastVisionModel

model_name = "Qwen/Qwen2-VL-2B-Instruct"
model, tokenizer = FastVisionModel.from_pretrained(
    model_name,
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth",
)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id
```

Apply LoRA for parameter-efficient fine-tuning:

```python
model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=True,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16,
    lora_alpha=32,
    lora_dropout=0,
    bias="none",
    random_state=59,
    use_rslora=False,
    loftq_config=None
)
```

## Dataset

The project uses the [5CD-AI/Viet-Receipt-VQA](https://huggingface.co/datasets/5CD-AI/Viet-Receipt-VQA) dataset. For demonstration, a subset of 1000 samples is used.

```python
from datasets import load_dataset

dataset_name = "5CD-AI/Viet-Receipt-VQA"
dataset = load_dataset(dataset_name, split="train").select(range(1000))
```

Each sample contains an image and a description. The data is converted into a conversational format:

```python
instruction = "Tổng hợp và mô tả nội dung của hóa đơn trong ảnh thành một đoạn văn"

def convert_to_conversation(sample):
    conversation = [
        { "role": "user",
          "content": [
            {"type": "text",  "text": instruction},
            {"type": "image", "image": sample["image"]} ]
        },
        { "role": "assistant",
          "content": [
            {"type": "text",  "text": sample["description"]} ]
        },
    ]
    return { "messages": conversation }

converted_dataset = [convert_to_conversation(sample) for sample in dataset]
```

## Training

Set up training arguments and start training:

```python
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig
from unsloth import is_bf16_supported

training_args = SFTConfig(
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 2,
    warmup_steps = 1,
    # max_steps = 200,
    num_train_epochs = 3,
    learning_rate = 5e-6,
    fp16 = not is_bf16_supported(),
    bf16 = is_bf16_supported(),
    logging_steps = 50,
    optim = "adamw_8bit",
    weight_decay = 0.01,
    lr_scheduler_type = "linear",
    seed = 59,
    output_dir = "outputs",
    report_to = "none",
    remove_unused_columns = False,
    dataset_text_field = "",
    dataset_kwargs = {"skip_prepare_dataset": True},
    dataset_num_proc = 4,
    max_seq_length = 2048,
)

FastVisionModel.for_training(model)

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    data_collator = UnslothVisionDataCollator(model, tokenizer),
    train_dataset = converted_dataset,
    args = training_args
)

trainer.train()
```

## Inference

After training, you can summarize new receipts:

```python
def prepare_chat_inputs(image, instruction, processor, device="cuda"):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction}
            ]
        }
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(device)
    return inputs

def run_inference(model, inputs, processor,
                  max_new_tokens=128, temperature=1.5, min_p=0.1):
    model.eval()
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            min_p=min_p,
            do_sample=True,
            pad_token_id=processor.tokenizer.eos_token_id
        )
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    return output_text

# Example usage:
image = dataset[100]["image"]
instruction = "Tổng hợp và mô tả nội dung của hóa đơn trong ảnh thành một đoạn văn"
inputs = prepare_chat_inputs(
    image=image,
    instruction=instruction,
    processor=tokenizer,
    device=device
)
output_text = run_inference(
    model=model,
    inputs=inputs,
    processor=tokenizer,
    max_new_tokens=1024,
    temperature=1.0,
    min_p=0.1
)
print(output_text)
```

## Saving and Uploading the Model

You can save and upload your trained model to the Hugging Face Hub:

```python
from huggingface_hub import login

login(token="YOUR_HF_TOKEN")

model.save_pretrained_merged(
    "YOUR_USERNAME/Qwen2VL_2B_Instruct_Tuning_ViReceipt_Sum",
    tokenizer,
    save_method="merged_4bit_forced",
    push_to_hub=True
)
```

## References

- [Qwen2-VL Models](https://huggingface.co/Qwen)
- [Unsloth Library](https://github.com/unslothai/unsloth)
- [TRL (Transformers Reinforcement Learning)](https://huggingface.co/docs/trl)
- [Viet-Receipt-VQA Dataset](https://huggingface.co/datasets/5CD-AI/Viet-Receipt-VQA)