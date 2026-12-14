import torch
import numpy as np
import polars as pl
import argparse 
from sklearn.metrics import accuracy_score, f1_score
from utilities import balance_df, partition_data
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    BitsAndBytesConfig,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import Dataset

def create_hf_dataset(X, y):
        # Generates an attention mask of 1s
        attention_masks = [[1] * len(seq) for seq in X]
        return Dataset.from_dict({
            "input_ids": X,
            "attention_mask": attention_masks,
            "labels": y
        })

def compute_metrics(eval_pred):
        logits, lbls = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(lbls, predictions),
            "f1": f1_score(lbls, predictions, average="binary")
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Try LLM finetuning")
    parser.add_argument("model_path", type=str, default="", help="")
    parser.add_argument("data_dir", type=str, default="", help="Data directory")
    parser.add_argument("--type", type=list, default=["a", "w", "s"], help="Notion to learn")
    parser.add_argument("--n_epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--export_path", type=str, default="trained_models/llm/", help="Export model path")

    args = parser.parse_args()

    arg_data_dir        = args.data_dir
    arg_model_path      = args.model_path
    arg_epochs          = args.n_epochs
    arg_lr              = args.learning_rate
    arg_export_path     = args.export_path
    
    # Reproducibility
    random_state    = 14
    # Configure QLoRA 4-bit NF4 Quantization
    bnb_config  = BitsAndBytesConfig(
        load_in_4bit    = True,
        bnb_4bit_quant_type = "nf4", 
        bnb_4bit_use_double_quant   = True,
        bnb_4bit_compute_dtype      = torch.bfloat16
    )

    # Load Tokenizer (Set eos_token as pad_token)
    tokenizer = AutoTokenizer.from_pretrained(arg_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    scenario_name   = "".join(args.type)
    export_path     = f"{arg_export_path}{scenario_name}/"
    # Load Base Model for Sequence Classification
    model   = AutoModelForSequenceClassification.from_pretrained(
        arg_model_path,
        num_labels  = 2,
        quantization_config = bnb_config,
        device_map  = "auto",
        trust_remote_code=True
    )
    model.config.pad_token_id   = tokenizer.pad_token_id
    model.config.use_cache      = False

    # Prepare adapters
    model   = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r   = 16,
        lora_alpha  = 32,
        target_modules  = ["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout    = 0.05,
        bias    = "none",
        task_type = TaskType.SEQ_CLS 
    )
    model = get_peft_model(model, lora_config)
    
    # Trainign data
    df_in       = pl.read_csv(arg_data_dir).filter(pl.col("qtype").is_in(args.type))
    df_train, df_dev, df_test   = partition_data(df_in)
    columns     = df_train.columns
    # Train set 
    X_train_raw = df_train.select(columns[:-1]).to_torch()
    y_train_raw = df_train.select(columns[-1:]).to_torch().squeeze()
    # Get done with the dev set
    X_val_raw   = df_dev.select(columns[:-1]).to_torch()
    y_val_raw   = df_dev.select(columns[-1:]).to_torch().squeeze()

    train_dataset   = create_hf_dataset(X_train_raw, y_train_raw)
    val_dataset     = create_hf_dataset(X_val_raw, y_val_raw)

    # Automatically pads batches to longest sequence's length
    data_collator   = DataCollatorWithPadding(tokenizer=tokenizer)

    # training, code stolen online
    training_args   = TrainingArguments(
        output_dir = export_path,
        per_device_train_batch_size = 4,
        per_device_eval_batch_size = 4,
        gradient_accumulation_steps = 4,
        learning_rate = arg_lr,
        num_train_epochs = arg_epochs,
        logging_steps = 10,
        bf16 = True, 
        optim = "paged_adamw_32bit", 
        
        # validation
        eval_strategy = "epoch",
        save_strategy = "epoch",
        load_best_model_at_end = True,
        metric_for_best_model = "eval_loss",
        greater_is_better = False,
        remove_unused_columns = False, 
    )
    # trainer, also stolen onlne
    trainer = Trainer(
        model = model,
        args = training_args,
        train_dataset = train_dataset,
        eval_dataset = val_dataset,
        data_collator = data_collator, 
        compute_metrics = compute_metrics
    )

    # Start training
    print("Starting fine-tuning...\n")
    trainer.train()
    
    # Save the best adapters
    trainer.model.save_pretrained(f"{export_path}adapters/")
    print(f"Training for {scenario_name} is completed and best adapters saved!")

    # Evaluate the data on the test set
    X_test_raw  = df_test.select(columns[:-1]).to_torch()
    y_test_raw  = df_test.select(columns[-1:]).to_torch().squeeze()
    test_dataset = create_hf_dataset(X_test_raw, y_test_raw)
    results = trainer.evaluate(eval_dataset=test_dataset)
    print(f"\nTest results for {arg_model_path}--{scenario_name}:")
    for key, value in results.items():
        print(f"{key}: {value:}")
