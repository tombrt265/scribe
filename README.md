# nn-char-guesser

A CRNN (CNN → BiLSTM → CTC) that reads lines of handwritten text, trained on the [IAM line dataset](https://huggingface.co/datasets/Teklia/IAM-line) from Hugging Face. CTC only needs the transcription of each line, so no per-character labels or segmentation are required and connected letters are handled.

```
uv sync
uv run scribe download   # fetch IAM lines into data/ (one-time, ~265 MB)
uv run scribe train      # train, saves model.pt
uv run scribe eval       # character / word error rate on the test set
uv run scribe guess      # read one random test line
uv run scribe guess --image line.png   # read your own line image
```

- Lines are resized to a fixed height of 64 px (width follows the aspect ratio), ink white on black. `data.preprocess_line` is the single place where model input is built.
- The charset is printable ASCII; lines with other characters are skipped.
- Training uses the train split, prints validation CER/WER per epoch and saves the final model. The test split is only used by `eval`.
- Decoding is greedy CTC by default. Optionally, CTC prefix beam search with a character n-gram LM (`decode.py`, `lm.py`) fixes spelling slips like "resalts" → "results":

  ```
  uv run scribe lm                        # build lm.pt from Wikitext-2 + IAM train lines
  uv run scribe tune --lm lm.pt           # pick --alpha / --beta on the validation split
  uv run scribe eval --lm lm.pt --alpha A --beta B   # greedy vs beam+LM on test
  uv run scribe guess --lm lm.pt
  ```

  The LM never sees the val or test transcriptions.
- `guess --image` expects a single cropped line of text (dark ink on light paper). Splitting a page into lines is not implemented.
