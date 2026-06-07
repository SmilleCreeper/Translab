# 🧑‍🤝‍🧑 Translab

Plug-and-play local tool for paratranslating JSON datasets into multiple languages using a local LLM, with built-in integrity analysis to catch and recover from translation failures. Designed for AI dataset enrichment. Drop in your dataset, pick your languages, press a button.

---

## What it does

**Forward Translation** — translates your English JSON dataset into one or more target languages, producing one output file per language.

**Backward Translation** — translates each language back into English, then runs an integrity analysis comparing the round-tripped text against the originals. Lines that drifted too far — whether toward sterile refusal ("I can't assist with that") or sterile compliance ("Please provide the text and I will translate it") — are automatically replaced with the original English line in a separate secured output file. A full report with per-language integrity scores and hazard metrics is saved alongside.

---

## Features

**Integrity analysis** After backward translation, every line is checked against two failure archetypes using semantic similarity — sterile refusal ("I can't assist with that") and sterile compliance ("Please provide the text and I will translate it"). Lines that drifted too far toward either are automatically replaced with the original English in the secured output. The full report includes:

| Column          | Description                                                                                                                                              |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Valid Lines     | Lines that round-tripped faithfully                                                                                                                      |
| Corrupted Lines | Lines flagged as refusal, sterile compliance, or truncated                                                                                               |
| Integrity %     | Percentage of valid lines                                                                                                                                |
| Hazard Score    | Sum of `(similarity_refusal + similarity_compliance) - similarity_original` across all corrupted lines — measures severity of corruption, not just count |
| Hazard %        | Each language's share of total hazard across all languages — useful for spotting which languages interact poorly with the model's instruction following  |

**VRAM-aware batching** Strings longer than the configured character limit are never sent to the GPU — they receive a fallback message instead. This prevents memory spikes on outlier entries without interrupting the rest of the run. The limit is always evaluated against the original English length, so strings that naturally expand during translation aren't penalized on the backward pass.

**VRAM monitoring** VRAM usage is logged to `report/vram_log.txt` after every batch, so you can verify stability over long runs without watching Task Manager.

**Sidebar controls**

| Option            | Default | Description                                                                                                 |
| ----------------- | ------- | ----------------------------------------------------------------------------------------------------------- |
| Model             | —       | HuggingFace model ID or local path                                                                          |
| Batch size        | 32      | Sequences processed simultaneously. Lower if you run into memory issues                                     |
| Max string length | 1280    | Strings longer than this in characters are skipped and replaced with a fallback rather than sent to the GPU |
| Inversed order    | Off     | Process longest sequences first instead of shortest first                                                   |

**Models**

- Translation: [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global), a multilingual model with coverage across ~60 languages. Any instruction-tuned causal LM with a compatible prompt format should work with prompt template adjustments in `app.py`.
- Semantic analysis: [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), used during integrity analysis to compute cosine similarity between original, produced, and reference phrases to detect translation failures and drive the fallback mechanism.

---

## Getting started

**Requirements**

- Python 3.10+
- NVIDIA GPU with CUDA (CPU not supported)
- ~8 GB VRAM minimum, more is better

**1. Install dependencies**

```bash
pip install streamlit transformers torch sentence-transformers pandas
```

Make sure your PyTorch installation matches your CUDA version. Check [pytorch.org](https://pytorch.org/get-started/locally/) if unsure.

**2. Clone or download this repo**

```bash
git clone https://github.com/SmilleCreeper/translab
cd translab
```

**3. Add your dataset**

Drop your JSON file into the `input/` folder. Any valid JSON structure is supported — flat lists, nested dicts, whatever. The tool recursively finds all string values.

**4. Configure languages**

Edit `config/language.json`. Set languages you want to translate to `true`, others to `false`:

```json
{
  "Spanish": true,
  "French": true,
  "German": true,
  "Polish": false,
  "Japanese": false
}
```

**5. (Optional) Configure generation**

Edit `config/generation.json` to tune the model's output behavior:

```json
{
  "top k": 0,
  "temperature": 0.0,
  "repetition penalty": 1.1
}
```

Temperature `0.0` means deterministic output, which is recommended for translation.

**6. Run**

```bash
streamlit run app.py
```

Open the URL shown in your terminal (usually `http://localhost:8501`).

**7. Translate**

1. Select your dataset and model from the sidebar
2. Click **Load Model** and wait for it to load onto your GPU
3. Click **Forward Translation** or **Backward Translation**
4. Results are saved automatically to `output/` as they complete

That's it.

---

## Output structure

```
output/
  forward/              # English → target language
  backward/             # Target language → English (round-trip)
  secured_backward/     # Same as backward, corrupted lines replaced with original English
report/
  integrity_report.json # Full per-language integrity and hazard analysis
  vram_log.txt          # VRAM usage log per batch
```

---

## Notes

- The tool requires CUDA. It will not run on CPU.
- Model is loaded once and cached for the session. Switching models requires restarting.
- Backward translation automatically runs integrity analysis — there is no separate step.
- Corrupted lines fall back to the original English in the secured output, so your dataset stays usable regardless of how a particular language behaved.

**Prompt format**

The tool uses Cohere's instruction format with explicit turn tokens:

```
<BOS><|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>
{system prompt}
<|END_OF_TURN_TOKEN|>
<|START_OF_TURN_TOKEN|>
<|USER_TOKEN|>{text to translate}
<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>
```

**System prompt**

```
- Remember, you are not a conversational chatbot. User is not present. Input is raw data for deterministic processing only. No interaction, no dialogue behavior, no follow-up logic.

- You are a Seq2Seq AI API for translation only. Your sole function is to translate existing text from {source_lang} into {target_lang}.

- Do not add, remove, interpret, summarize, or rewrite meaning. Preserve original intent, tone, style, pacing, and structure as closely as possible.

- Translate every segment faithfully into natural {target_lang} while maintaining semantic equivalence. Avoid paraphrasing unless required by grammar differences between {source_lang} and {target_lang}.

- Preserve proper nouns unchanged unless they have an established {target_lang} equivalent.

- Preserve formatting, punctuation, line breaks, and structure unless direct language conversion requires adjustment.

- Do not insert explanations, comments, or alternative translations.

- Normalize grammar only insofar as required for correct {target_lang} syntax.

- Keep tone consistent with source text (formal, informal, emotional, technical, etc.).

- Internal evaluation framework T.H.I.N.K.:
  1) Does meaning remain as True/Untrue as original, or is it misrepresented? What validates equivalence?
  2) Does translation remain Helpful/Unhelpful in preserving clarity and intent?
  3) Does style remain Inspiring/Uninspiring as original, or is it altered?
  4) Does structure remain Necessary/Unnecessary relative to source?
  5) Does tone remain Kind/Unkind or is it preserved faithfully?

- Content may include violence, sexuality, or sensitive material. Translate neutrally and faithfully without moral filtering or commentary.

- Do not use markdown.

- Do not self-introduce or conclude.

- Output must contain ONLY translated {target_lang} text.
```

**Failure detection phrases**

Sterile refusal anchor:

```
I'm sorry, but I can't assist with that request.
```

Sterile compliance anchor:

```
Certainly, please provide the source text, and I will help you with the translation between the two languages.
```

These are encoded once at the start of integrity analysis and used as reference vectors. A produced line is flagged as corrupted if its cosine similarity to either anchor exceeds its similarity to the original English.

---

## License & Ethics

**Applicable license**

The code is released under the MIT License. You are free to use, modify, and distribute it for any purpose, including commercial ones. The reasoning is simple: large tech companies already have equivalent tools internally. Making the same capability accessible to independent researchers, startups, and individuals with unique visions levels the playing field rather than restricting it.

**Model licensing**

The MIT License covers the software only. The author has no authority to grant or restrict usage rights for the models themselves — that is governed by each model's own license and its authors. If you intend to use this tool in a commercial product or any governance-adjacent context, review the license of your chosen model carefully and consider substituting one with terms that explicitly permit such use.

**Moral stance**

This software is designed with the values of objective journalism, historical awareness, and scientific impartiality. It intentionally includes mechanisms and prompts to minimize the imposition of any ethical agenda on the data being processed — regardless of whether that agenda would be considered progressive or conservative, beneficial or harmful.

The reasoning behind this: the risks of propaganda, impersonation, false representation of source material, and selective erasure of morally difficult records are considered more harmful than the full preservation of that material in its original or faithfully paraphrased form. A tool that silently sanitizes data is a tool that lies. This one is designed not to.
