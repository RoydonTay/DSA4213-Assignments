import time
import argparse
import os
import sys

try:
    import numpy as np
    import evaluate
    import trackio
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    from peft import get_peft_model, LoraConfig, TaskType
except Exception:
    # Let the user know to install dependencies
    print("Missing dependencies: please run 'pip install -r requirements.txt'")

def tokenize_batch(examples, tokenizer):
    examples["text"] = [f"{col1} {col2}" for col1, col2 in zip(examples['1'], examples['2'])]
    return tokenizer(examples["text"], padding="max_length", truncation=True)


def compute_metrics_fn(metric):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)
    return compute_metrics


def main():
    parser = argparse.ArgumentParser(description="Train BERT classifier on Amazon reviews (from notebook).")
    parser.add_argument("--hf_token", required=True, help="Hugging Face token to login/push model and use Hub features")
    parser.add_argument("--hf_user", required=True, help="Hugging Face username used for hub_model_id and trackio space")
    parser.add_argument("--no_peft", action="store_true", help="If set, skip the LoRA (PEFT) fine-tuning step")
    args = parser.parse_args()

    HF_USER = args.hf_user
    token = args.hf_token

    # Login to HF hub when possible
    try:
        from huggingface_hub import login
        login(token=token)
    except Exception as e:
        print("Warning: could not log in to Hugging Face Hub:", e)

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset("Cowboygarage/amazon-reviews-kaggle")

    # Select subsets (match notebook)
    train_dataset = dataset["train"].select(range(8000))
    val_dataset = dataset["train"].select(range(8000, 9000))
    test_dataset = dataset["test"].select(range(1000))

    print(f"Train samples: {len(train_dataset['label'])}")

    # Tokenizer and tokenization
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
    train_dataset = train_dataset.map(lambda ex: tokenize_batch(ex, tokenizer), batched=True)
    val_dataset = val_dataset.map(lambda ex: tokenize_batch(ex, tokenizer), batched=True)
    test_dataset = test_dataset.map(lambda ex: tokenize_batch(ex, tokenizer), batched=True)

    # Model
    model = AutoModelForSequenceClassification.from_pretrained("google-bert/bert-base-cased", num_labels=2)

    # Metric
    metric = evaluate.load("accuracy")
    compute_metrics = compute_metrics_fn(metric)

    # Disable wandb (not used)
    os.environ["WANDB_DISABLED"] = "true"

    # Training arguments for full fine-tuning
    training_args = TrainingArguments(
        output_dir="amazon_review_classifier_full",
        eval_strategy="epoch",
        hub_model_id=f"{HF_USER}/bert-amazon-review-classifier-full-finetuning",
        push_to_hub=True,
        num_train_epochs=10,
        bf16=False,
        optim="adamw_torch",
        logging_strategy="steps",
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="trackio",
        run_name="BERT-Amazon-reviews-full-finetune",
        trackio_space_id=f"{HF_USER}/Assignment3-test",
        project="amazon-reviews-full-finetuning",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    print("Starting full fine-tuning...")
    start = time.time()
    train_results = trainer.train()
    end = time.time()
    elapsed = end - start

    metrics = train_results.metrics
    # Prefer runtime from trainer metrics if present
    runtime = metrics.get('train_runtime', elapsed)
    print(f"Time taken for full-finetuning: {runtime} seconds")

    # Print TrackIO dashboard links if available via training args
    try:
        space = training_args.trackio_space_id
        project = training_args.project
        run_name = training_args.run_name
        # TrackIO dashboard link pattern isn't universally fixed; provide helpful info
        print("TrackIO info:")
        print(f"  trackio_space_id: {space}")
        print(f"  project: {project}")
        print(f"  run_name: {run_name}")
        print(f"  (Open https://huggingface.co/spaces/{HF_USER}/{space} or check TrackIO dashboard in your Hugging Face account.)")
    except Exception:
        pass

    if not args.no_peft:
        print("\nStarting LoRA (PEFT) fine-tuning...")
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
        )

        lora_model = get_peft_model(model, peft_config)

        training_args_peft = TrainingArguments(
            output_dir="amazon_review_classifier_lora",
            eval_strategy="epoch",
            hub_model_id=f"{HF_USER}/bert-amazon-review-classifier-lora",
            push_to_hub=True,
            num_train_epochs=10,
            bf16=False,
            optim="adamw_torch",
            logging_strategy="steps",
            logging_steps=50,
            report_to="trackio",
            run_name="BERT-Amazon-reviews-lora-finetune",
            trackio_space_id=f"{HF_USER}/Assignment3-test",
            project="amazon-reviews-lora-finetuning",
        )

        trainer_peft = Trainer(
            model=lora_model,
            args=training_args_peft,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
        )

        start2 = time.time()
        lora_train_results = trainer_peft.train()
        end2 = time.time()
        elapsed2 = end2 - start2

        lora_metrics = lora_train_results.metrics
        runtime2 = lora_metrics.get('train_runtime', elapsed2)
        print(f"Time taken for lora-finetuning: {runtime2} seconds")

        try:
            space2 = training_args_peft.trackio_space_id
            project2 = training_args_peft.project
            run_name2 = training_args_peft.run_name
            print("TrackIO info (LoRA):")
            print(f"  trackio_space_id: {space2}")
            print(f"  project: {project2}")
            print(f"  run_name: {run_name2}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
