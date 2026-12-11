# Lab 9 — Sequence-to-Sequence Translation with LSTM + Bahdanau Attention

## What this lab is

`Lab_09_Seq2Seq_Attention.ipynb` builds a **Seq2Seq LSTM encoder–decoder with Bahdanau (additive) attention** in TensorFlow/Keras and uses it to translate short English sentences into French. Same model shape as the reference implementation (LSTM encoder + LSTM decoder + custom Bahdanau attention layer, evaluated with BLEU), written from scratch here.

```
English words ──► Embedding ──► LSTM encoder ──► encoder outputs + final state
                                                        │  ▲ attention
French words ──► Embedding ──► LSTM decoder ──► attention context ──► Dense → next French word
```

## Data

A small hand-built set of **120 English–French sentence pairs** (greetings, food, family, travel, weather; French written without accents to keep tokenisation simple), split **110 train / 10 test** (`random_state=42`). Deliberately tiny so the whole lab trains in about a minute on CPU — the point is the mechanism (encoder, attention, greedy decoding, BLEU), not a production translator.

## Results (executed 2026-12-06, CPU, TensorFlow 2.19.0)

- Model: embedding 64, LSTM 128 (encoder + decoder), Bahdanau attention, teacher forcing, 120 epochs, batch 16
- Training: **17.4 s**, final loss 0.0642, token accuracy 0.9961
- **Test set (10 unseen sentences): exact-match 0/10, mean sentence BLEU-4 0.457** (mean n-gram precisions P1 0.537, P2 0.437, P3 0.458, P4 0.483, add-one smoothed)
- **Training examples (seen in training): 6/6 exact** — the decoder works; the test errors are a generalisation limit, not a broken decoder
- **Ablation (same model without attention): mean sentence BLEU-4 0.514, exact 1/10** — attention is *slightly worse* on this tiny test set (difference −0.057). That is the honest small-data finding, matching the reference implementation's note that removing attention was competitive on small data; it is not a general claim about attention.
- Attention heatmap included for one test sentence (generated French words × input English words).

## Epochs — what they are and where they are

An **epoch** is one full pass through all the training data. This lab trains for **120 epochs**: the model goes through the 110 training sentence pairs 120 times. In the notebook this is set in Section 4 as `EMB_DIM, UNITS, EPOCHS = 64, 128, 120` and used in Section 5 in `train_model.fit(..., batch_size=16, epochs=EPOCHS, verbose=0)` (the no-attention ablation in Section 8 uses the same 120 epochs for a fair comparison). With batch size 16 there are 7 weight updates per epoch, so 840 updates in total.

Why 120: the dataset is tiny, so many repetitions are needed to learn the word mappings; as epochs increase the training loss falls (final loss 0.0642, token accuracy 0.9961, 17.4 s on CPU) and the notebook's loss-vs-epoch plot (Section 5) shows the curve flattening out. Far more epochs would mainly increase memorisation of the training sentences (overfitting) rather than improve translation of unseen sentences.

## Honest limits

120 hand-written pairs is a toy dataset. The model memorises training phrases and cannot translate new vocabulary; test sentences are new word combinations, so several translations get words wrong (e.g. "the dog is small" → "le chien est grand"). A real translator needs thousands of sentences. BLEU on 10 sentences is noisy — one wrong word moves the score a lot — which is why the exact-match count is reported next to it. The reference implementation's BLEU-4 of 0.0202 on Amazon reviews shows the same lesson at larger scale.

## Live frontend

Open the live Lab 9 frontend (no install needed): https://lab9-lab10-ai-frontend-rehmanchaudhary.vercel.app/#lab9

It is a browser demo using this lab's 120 example pairs and vocabulary — exact lab sentences translate exactly, unknown words are flagged — not the trained Keras model running live. Training facts (120 epochs, final loss 0.0642, BLEU-4 0.457) are shown on the page.

## How to run

```bash
jupyter nbconvert --to notebook --execute --inplace Lab_09_Seq2Seq_Attention.ipynb
```

Requires `tensorflow`, `numpy`, `matplotlib`. No download, no API key. Runs on CPU in ~1 minute.

## Reference note

Model shape only (Seq2Seq LSTM + Bahdanau attention + BLEU + no-attention ablation) follows the Arham Lab 9 reference. All code, data and text here were written from scratch; nothing was copied.
