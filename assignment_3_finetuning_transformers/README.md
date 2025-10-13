# Amazon Reviews BERT Finetuning

This folder contains a converted script `main.py` derived from the notebook `bert-for-amazon-reviews-sentiment-classification.ipynb`.
However, I was unable to test the training using `main.py` due to limited local compute resource. To test the model training code directly
from Kaggle environment, you may make a copy of my Kaggle notebook (see instructions below).

Other files include:
- `both_wrong_classification.csv`: contains samples from test dataset that both models trained with full finetuning and LoRA finetuning made mistakes with, used for error analysis.
- `error-analysis-amazon-reviews,ipynb`: contains code to run inference of both models on test dataset to generate the csv.
- `convert_kaggle_to_hugggingface_dataset.ipynb`: contains code that retrieved the original dataset from Kaggle and converted it into a Huggingface dataset that can be used directly
  by Trainer API.

## Testing the Kaggle Notebook (Recommended)

1. Make a copy of my notebook in this link: https://www.kaggle.com/code/roydontay/bert-for-amazon-reviews-sentiment-classification

2. Input your HuggingFace Username and Token into the third cell.

3. Delete the 2nd cell (cell that uses `UserSecretsClient()`). This cell was created for my convenience but will not work unless you add
your HuggingFace token into Kaggle Secrets.

4. Run all the code.

## Testing locally (Warning: not yet tested):

1. Install required packages (preferably in a virtual environment):

```bash
pip install -r requirements.txt
```

2. Run training with your Hugging Face token:

```bash
python main.py --hf_token YOUR_HF_TOKEN --hf_user YourHFUsername
```

To skip the LoRA (PEFT) fine-tuning step, add `--no_peft`.

What the script prints:
- Time taken for full-finetuning
- TrackIO info (space/project/run_name) for both full and LoRA runs (if PEFT runs)

Notes:
- The script omits printing the classification report and confusion matrix.
- Ensure your environment has access to GPU and the Hugging Face Hub credentials if you want to push models to the Hub.
