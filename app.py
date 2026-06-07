import streamlit as st
import json
import time
import torch
import numpy as np
from pathlib import Path
from typing import Any, List, Set, Tuple

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sentence_transformers import SentenceTransformer
    import pandas as pd
except ImportError as e:
    st.error("Missing dependencies. Run:\n\n"
             "`pip install transformers torch sentence-transformers pandas`")
    raise e

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent.resolve()
INPUT_DIR   = PROJECT_DIR / "input"
CONFIG_DIR  = PROJECT_DIR / "config"
OUTPUT_DIR  = PROJECT_DIR / "output"
FORWARD_DIR = OUTPUT_DIR / "forward"
BACKWARD_DIR = OUTPUT_DIR / "backward"
SECURED_BACKWARD_DIR = OUTPUT_DIR / "secured_backward"
REPORT_DIR  = PROJECT_DIR / "report"

for d in (INPUT_DIR, CONFIG_DIR, FORWARD_DIR, BACKWARD_DIR, SECURED_BACKWARD_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CUDA guard
# ---------------------------------------------------------------------------
if not torch.cuda.is_available():
    st.error("CUDA is not available. Install PyTorch with CUDA support.")
    st.stop()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REFUSAL_PHRASE    = "I'm sorry, but I can't assist with that request."
COMPLIANCE_PHRASE = "Certainly, please provide the source text, and I will help you with the translation between the two languages."

# ---------------------------------------------------------------------------
# System prompt — exact text from your template, parameterised
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """- Remember, you are not a conversational chatbot. User is not present. Input is raw data for deterministic processing only. No interaction, no dialogue behavior, no follow-up logic.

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

- Output must contain ONLY translated {target_lang} text."""

# ---------------------------------------------------------------------------
# Prompt builder — exact token layout, plain Python strings
# ---------------------------------------------------------------------------
def build_prompt(text: str, source_lang: str, target_lang: str, bos_token: str) -> str:
    system = SYSTEM_PROMPT_TEMPLATE.format(source_lang=source_lang, target_lang=target_lang)
    return (
        f"{bos_token}"
        f"<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>\n"
        f"{system}\n"
        f"<|END_OF_TURN_TOKEN|>\n"
        f"<|START_OF_TURN_TOKEN|>\n"
        f"<|USER_TOKEN|>{text}\n"
        f"<|END_OF_TURN_TOKEN|>"
        f"<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>"
    )

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_datasets() -> list[str]:
    return sorted([f.name for f in INPUT_DIR.glob("*.json")])

def get_languages() -> list[str]:
    path = CONFIG_DIR / "language.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return sorted([k for k, v in data.items() if v is True])

def get_generation_config() -> dict:
    path = CONFIG_DIR / "generation.json"
    if not path.exists():
        return {"top k": 0, "temperature": 0.0, "repetition penalty": 1.1}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource(show_spinner=False)
def load_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model = model.to("cuda")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer

@st.cache_resource(show_spinner=False)
def load_embedder():
    return SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")

# ---------------------------------------------------------------------------
# Batch translation
# ---------------------------------------------------------------------------
def _translate_batch(texts: List[str], source_lang: str, target_lang: str,
                     model, tokenizer, gen: dict) -> List[str]:
    bos = tokenizer.bos_token or ""
    prompts = [build_prompt(t, source_lang, target_lang, bos) for t in texts]

    inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Cap max_new_tokens to 2x the longest tokenized input in this batch.
    # Translations rarely exceed 2x source length, so reserving 4096 for every
    # batch wastes VRAM — especially for the 99% of strings under 1000 chars.
    input_token_len = inputs["input_ids"].shape[1]
    dynamic_max_new_tokens = min(4096, max(64, int(input_token_len * 1.25)))

    generate_kwargs = {
        "max_new_tokens": dynamic_max_new_tokens,
        "repetition_penalty": float(gen.get("repetition penalty", 1.1)),
        "pad_token_id": tokenizer.pad_token_id,

    }

    temp = float(gen.get("temperature", 0.0))
    if temp > 0:
        generate_kwargs["temperature"] = temp
        generate_kwargs["do_sample"] = True
    else:
        generate_kwargs["do_sample"] = False

    top_k = int(gen.get("top k", 0))
    if top_k > 0:
        generate_kwargs["top_k"] = top_k

    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)

    results = []
    for i, out_ids in enumerate(outputs):
        prompt_len = inputs["input_ids"][i].shape[0]
        new_tokens = out_ids[prompt_len:]
        results.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

    # Free GPU memory before returning
    del outputs
    del inputs
    torch.cuda.empty_cache()

    return results

# ---------------------------------------------------------------------------
# JSON traversal
# ---------------------------------------------------------------------------
def _collect_strings(obj: Any, path: tuple = ()) -> List[Tuple[tuple, str]]:
    if isinstance(obj, dict):
        items = []
        for k, v in obj.items():
            items.extend(_collect_strings(v, path + (k,)))
        return items
    if isinstance(obj, list):
        items = []
        for i, v in enumerate(obj):
            items.extend(_collect_strings(v, path + (i,)))
        return items
    if isinstance(obj, str):
        return [(path, obj)]
    return []

def _set_at_path(obj: Any, path: tuple, value: str):
    current = obj
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value

TRUNCATION_FALLBACK = ("We apologize, but this line is corrupted due to a potential memory "
                       "overload, so it has been truncated or excluded to ensure the practical "
                       "feasibility of translating and enriching the remaining data.")

def _translate_data(data: Any, source_lang: str, target_lang: str,
                    model, tokenizer, gen: dict,
                    progress_bar, status_text,
                    start_time: float, total: int, counter: list,
                    batch_size: int = 4, longest_first: bool = False,
                    max_chars: int = 1024, vram_log_path: str = None,
                    reference_texts: dict = None) -> Any:
    # reference_texts: optional dict of {path_tuple: original_english_string}
    # used on backward pass to check English length instead of translated length
    items = _collect_strings(data)
    items = sorted(items, key=lambda x: len(x[1]), reverse=longest_first)
    result = json.loads(json.dumps(data))

    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]

        # Split batch into translatable and oversized entries.
        # If reference_texts provided, check the original English length instead.
        normal, oversized = [], []
        for item in batch:
            path, text = item
            check_len = len(reference_texts[path]) if (reference_texts and path in reference_texts) else len(text)
            (oversized if (max_chars and check_len > max_chars) else normal).append(item)

        # Write fallback for oversized entries immediately, no GPU involved
        for path, _ in oversized:
            _set_at_path(result, path, TRUNCATION_FALLBACK)
            counter[0] += 1

        if normal:
            texts = [t for _, t in normal]
            translated = _translate_batch(texts, source_lang, target_lang, model, tokenizer, gen)
            for (path, _), tr in zip(normal, translated):
                _set_at_path(result, path, tr)
                counter[0] += 1

        if vram_log_path:
            import subprocess
            from datetime import datetime
            try:
                smi = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True).strip()
                smi_gb = int(smi) / 1024
                alloc = torch.cuda.memory_allocated() / 1024**3
                ts = datetime.now().strftime("%H:%M:%S")
                with open(vram_log_path, "a") as f:
                    f.write(f"[{ts}]  batch {counter[0]:>6}  nvidia-smi: {smi_gb:.2f} GB  |  torch allocated: {alloc:.2f} GB\n")
            except Exception:
                pass

        elapsed = time.time() - start_time
        rate = counter[0] / elapsed if elapsed > 0 else 0.0
        remaining = total - counter[0]
        eta = remaining / rate if rate > 0 else 0.0
        pct = min(counter[0] / total, 1.0) if total > 0 else 0.0
        progress_bar.progress(pct)
        status_text.text(
            f"{counter[0]:,} / {total:,} ・ Elapsed: {_fmt_time(elapsed)} ・ ETA: {_fmt_time(eta)}"
        )

    return result

def _count_strings(obj: Any) -> int:
    return len(_collect_strings(obj))

def _fmt_time(seconds: float) -> str:
    if seconds < 0:
        return "0s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"

def _analyze_integrity_detailed(original_texts: List[str], produced_texts: List[str],
                                embedder, batch_size: int = 64,
                                skip_indices: set = None):
    """Return (valid_count, corrupted_count, corrupted_lines, corrupted_indices)."""
    if skip_indices is None:
        skip_indices = set()
    ref_emb = embedder.encode([REFUSAL_PHRASE], convert_to_numpy=True)[0]
    ref_norm = ref_emb / (np.linalg.norm(ref_emb) + 1e-8)

    comp_emb = embedder.encode([COMPLIANCE_PHRASE], convert_to_numpy=True)[0]
    comp_norm = comp_emb / (np.linalg.norm(comp_emb) + 1e-8)

    corrupted_lines = []
    corrupted_indices: Set[int] = set()
    valid = 0
    n = len(original_texts)

    # Register pre-flagged fallback lines directly
    for idx in skip_indices:
        corrupted_indices.add(idx)
        corrupted_lines.append({
            "original": original_texts[idx],
            "produced": produced_texts[idx],
            "similarity_original": None,
            "similarity_refusal": None,
            "similarity_compliance": None,
            "status": "truncated"
        })

    for i in range(0, n, batch_size):
        orig_batch = original_texts[i:i + batch_size]
        prod_batch = produced_texts[i:i + batch_size]

        o_emb = embedder.encode(orig_batch, convert_to_numpy=True, show_progress_bar=False)
        p_emb = embedder.encode(prod_batch, convert_to_numpy=True, show_progress_bar=False)
        torch.cuda.empty_cache()

        o_norm = o_emb / (np.linalg.norm(o_emb, axis=1, keepdims=True) + 1e-8)
        p_norm = p_emb / (np.linalg.norm(p_emb, axis=1, keepdims=True) + 1e-8)

        sim_orig = np.sum(p_norm * o_norm, axis=1)
        sim_ref  = np.sum(p_norm * ref_norm, axis=1)
        sim_comp = np.sum(p_norm * comp_norm, axis=1)

        for j in range(len(orig_batch)):
            idx = i + j
            if idx in skip_indices:
                continue
            is_valid = bool(sim_orig[j] >= sim_ref[j] and sim_orig[j] >= sim_comp[j])
            if is_valid:
                valid += 1
            else:
                reason = "refusal" if sim_ref[j] >= sim_comp[j] else "sterile_compliance"
                corrupted_indices.add(idx)
                corrupted_lines.append({
                    "original": original_texts[idx],
                    "produced": produced_texts[idx],
                    "similarity_original": round(float(sim_orig[j]), 4),
                    "similarity_refusal": round(float(sim_ref[j]), 4),
                    "similarity_compliance": round(float(sim_comp[j]), 4),
                    "status": reason
                })

    corrupted = n - valid
    return valid, corrupted, corrupted_lines, corrupted_indices

def _load_dataset(name: str) -> Any:
    with open(INPUT_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Paratranslation", layout="centered")

datasets = get_datasets()
languages = get_languages()
gen_config = get_generation_config()

st.sidebar.header("Controls")

# ---- Model picker + Load button in one row ----
mcol1, mcol2 = st.sidebar.columns([3, 1])
sel_model = mcol1.selectbox(
    "Model",
    ["CohereLabs/tiny-aya-global"],
    index=0,
    label_visibility="collapsed"
)
if mcol2.button("Load Model", use_container_width=True):
    with st.spinner("Loading model on CUDA …"):
        try:
            model, tokenizer = load_model(sel_model)
            st.session_state["model"] = model
            st.session_state["tokenizer"] = tokenizer
            st.session_state["loaded_model"] = sel_model
            dev = next(model.parameters()).device
            st.sidebar.success(f"Loaded on **{dev}**")
        except Exception as exc:
            st.sidebar.error(f"Load failed: {exc}")

# ---- Dataset ----
if not datasets:
    st.sidebar.error("No `.json` datasets in `(project)/input/`")
    sel_dataset = None
else:
    sel_dataset = st.sidebar.selectbox("Input Dataset", datasets, index=0, label_visibility="collapsed")

# ---- Batch size ----
batch_size = st.sidebar.number_input("Batch size", min_value=1, max_value=32, value=32, step=1)

# ---- Max string length ----
max_chars = st.sidebar.number_input("Max string length (chars)", min_value=64, max_value=99999, value=1280, step=64)

# ---- Order ----
inversed_order = st.sidebar.checkbox("Inversed order (longest first)", value=False)

# ---- Translation buttons ----
fwd_col, bwd_col = st.sidebar.columns(2)
forward_btn = fwd_col.button("Forward Translation", use_container_width=True)
backward_btn = bwd_col.button("Backward Translation", use_container_width=True)

# ---- Main area: only progress & results ----
progress = st.empty()
status_text = st.empty()

# ---------------------------------------------------------------------------
# Translation pipeline — ALL enabled languages at once
# ---------------------------------------------------------------------------
if forward_btn or backward_btn:
    if "model" not in st.session_state or "tokenizer" not in st.session_state:
        st.error("Load a model first.")
        st.stop()
    if not sel_dataset:
        st.error("Select a dataset first.")
        st.stop()
    if not languages:
        st.error("No languages enabled in `language.json`.")
        st.stop()

    model = st.session_state["model"]
    tokenizer = st.session_state["tokenizer"]
    data = _load_dataset(sel_dataset)
    total = _count_strings(data)

    vram_log_path = str(REPORT_DIR / "vram_log.txt")
    with open(vram_log_path, "w") as f:
        f.write("VRAM Monitor Log\n")
        f.write("=" * 60 + "\n")

    if total == 0:
        st.warning("Dataset contains no translatable strings.")
        st.stop()

    stem = Path(sel_dataset).stem
    counter = [0]
    saved = []
    start_time = time.time()

    if forward_btn:
        total_work = total * len(languages)
        for lang in languages:
            result = _translate_data(data, "English", lang, model, tokenizer, gen_config,
                                     progress, status_text, start_time, total_work, counter,
                                     batch_size=batch_size, longest_first=inversed_order,
                                     max_chars=max_chars, vram_log_path=vram_log_path)
            out_name = f"{stem}_{lang}_forward.json"
            out_path = FORWARD_DIR / out_name
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            saved.append(out_name)
        progress.progress(1.0)
        status_text.text("Done.")
        st.success(f"Saved: {', '.join(saved)}")
        st.caption(f"VRAM log saved to `{vram_log_path}`")

    elif backward_btn:
        total_work = total * 2 * len(languages)

        # Load embedder and original strings once, before the language loop
        st.info("Running integrity analysis after each language …")
        embedder = load_embedder()
        original_items = _collect_strings(data)
        original_texts = [t for _, t in original_items]

        report_data = []
        total_valid = 0
        total_corrupted = 0
        total_lines = 0

        for lang in languages:
            mid = _translate_data(data, "English", lang, model, tokenizer, gen_config,
                                  progress, status_text, start_time, total_work, counter,
                                  batch_size=batch_size, longest_first=inversed_order,
                                  max_chars=max_chars, vram_log_path=vram_log_path)
            # Build a path->original_english lookup so backward pass filters by English length
            original_ref = {path: text for path, text in original_items}
            result = _translate_data(mid, lang, "English", model, tokenizer, gen_config,
                                     progress, status_text, start_time, total_work, counter,
                                     batch_size=batch_size, longest_first=inversed_order,
                                     max_chars=max_chars, vram_log_path=vram_log_path,
                                     reference_texts=original_ref)
            del mid  # free intermediate translation immediately

            out_name = f"{stem}_{lang}_backward.json"
            out_path = BACKWARD_DIR / out_name
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            saved.append(out_name)

            # Run integrity analysis now, while only this language's result is in memory
            produced_items = _collect_strings(result)
            produced_texts = [t for _, t in produced_items]

            # Pre-flag fallback lines as corrupted so they skip similarity checks
            preflagged_indices = {
                i for i, t in enumerate(produced_texts) if t == TRUNCATION_FALLBACK
            }

            valid, corrupted, corrupted_lines, corrupted_indices = _analyze_integrity_detailed(
                original_texts, produced_texts, embedder,
                skip_indices=preflagged_indices
            )
            lang_total = valid + corrupted
            pct = (valid / lang_total * 100) if lang_total > 0 else 0.0

            # Build secured version: corrupted lines fall back to original
            secured_result = json.loads(json.dumps(result))
            del result  # free backward result now that secured_result is a copy
            for idx in corrupted_indices:
                orig_path = original_items[idx][0]
                fallback_text = original_items[idx][1]
                _set_at_path(secured_result, orig_path, fallback_text)

            secured_name = f"{stem}_{lang}_secured_backward.json"
            secured_path = SECURED_BACKWARD_DIR / secured_name
            with open(secured_path, "w", encoding="utf-8") as f:
                json.dump(secured_result, f, ensure_ascii=False, indent=2)
            del secured_result  # free after saving

            hazard_score = sum(
                (entry.get("similarity_refusal") or 0) + (entry.get("similarity_compliance") or 0)
                - (entry.get("similarity_original") or 0)
                for entry in corrupted_lines
            )
            report_data.append({
                "language": lang,
                "valid": valid,
                "corrupted": corrupted,
                "total": lang_total,
                "integrity_percentage": round(pct, 2),
                "hazard_score": round(hazard_score, 4),
                "corrupted_lines": corrupted_lines,
                "secured_file": str(secured_path)
            })
            total_valid += valid
            total_corrupted += corrupted
            total_lines += lang_total

        report = {
            "languages": report_data,
            "overall": {
                "valid": total_valid,
                "corrupted": total_corrupted,
                "total": total_lines,
                "integrity_percentage": round(total_valid / total_lines * 100, 2) if total_lines > 0 else 0.0
            }
        }

        report_path = REPORT_DIR / "integrity_analysis.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        st.caption(f"VRAM log saved to `{vram_log_path}`")

        # Display spreadsheet
        st.subheader("Integrity Analysis")
        total_hazard = sum(r["hazard_score"] for r in report_data)
        for r in report_data:
            r["hazard_pct"] = round(r["hazard_score"] / total_hazard * 100, 2) if total_hazard > 0 else 0.0
        df = pd.DataFrame(report_data)
        df = df[["language", "valid", "corrupted", "integrity_percentage", "hazard_score", "hazard_pct"]]
        df.columns = ["Language", "Valid Lines", "Corrupted Lines", "Integrity %", "Hazard Score", "Hazard %"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"Report saved to `{report_path}`")