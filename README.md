# Learning Notions of Responsibility

## 1. Setting up the environment
- Create new virtual env

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

- Install PIP packages

```bash
pip3 install -r requirements.txt
```

## 2. Generate the dataset:

```bash
python3 -m games.pac_cnf <number of agents> <number of samples per class>
```

Wait for the dataset to be generated

## 3: Train FF models

```bash
python3 model_pac.py <the exported CSV> --type <a, w, s, ws, aws> --export_path <where you want to export your model to>
```

## 4. Finetune LLM

```bash
python3 model_llm.py <huggingface model> <the exported CSV> --type <as explained above> --export_path <as explained above>
```

## Caveats

This code is uploaded alongside a formal submission to AAAI 27 and is not meant to be distributed.