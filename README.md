# Predicting CEFR reading levels

Experiments in classifying English texts into six CEFR levels from A1 through C2. The repository contains several dataset variants and separate training scripts for BERT, CNN, GRU and LSTM classifiers.

## Choose an experiment

| Entry point | Input under [Dataset](Dataset/) | Representation |
| --- | --- | --- |
| [BERT](BERT/BERT.py) | `truncated_cefr_dataset.csv` | Tokenized `text` with mapped `label` values |
| [CNN](CNN/CNNmodel.py) | `balanced_cefr_dataset.csv` | Word2Vec embeddings of `padded_text` |
| [GRU](GRU/GRUmodel.py) | `balanced_cefr_dataset.csv` | Word2Vec sequences |
| [LSTM](LSTM/LSTMW2V.py) | `balanced_cefr_dataset.csv` | Word2Vec sequences |

## Prepare a run

1. Create a Python virtual environment. Install `torch pandas numpy scikit-learn matplotlib`. Add `transformers accelerate` for BERT or `gensim` for the Word2Vec models.
2. Replace the absolute paths in the selected script with local dataset, model and output paths. BERT expects a local `bert-base-uncased` model and tokenizer, which are absent from this checkout. The Word2Vec experiments expect `GoogleNews-vectors-negative300.bin.gz`, which is external to this repository.
3. Choose a new checkpoint path to preserve any existing weights, particularly `GRU/gru_trained.pth`. Run the chosen script from the repository root, for example `python CNN/CNNmodel.py`.

## Comparing results

Start with the per-class metrics and confusion matrices. Check that the input rows and train/test splits match before attributing score differences to architecture. The scripts use different dataset variants.

The [experiment notes](General%20notes.txt) describe overfitting with a 272-token limit. [calculate_length.py](calculate_length.py) explores a different length estimate. Review the preprocessing and sampling scripts before regenerating any CSV files.
