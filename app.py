import os
import json
import io
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

try:
    import langextract as lx
    from langextract.data import ExampleData, Extraction
except ImportError:  # pragma: no cover
    lx = None  # type: ignore
    ExampleData = Extraction = None  # type: ignore

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore



PROMPT_PATH = os.path.join("config", "prompt.txt")
EXAMPLES_PATH = os.path.join("config", "examples.json")

DEFAULT_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4o")

# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_KEY = None

st.set_page_config(page_title="Belief Extractor", page_icon="🛕", layout="wide")
st.title("🛕 Belief / Teaching Extractor")
st.caption("Extract beliefs about non-judgemental awareness from long-form meditation transcripts using LangExtract + OpenAI")


@st.cache_data(show_spinner=False)
def load_prompt_and_examples() -> Tuple[str, List[Dict[str, Any]]]:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        prompt = f.read().strip()
    with open(EXAMPLES_PATH, "r", encoding="utf-8") as f:
        examples = json.load(f)
    return prompt, examples


def read_pdf_to_text(pdf_bytes: bytes) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf not installed")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for page in reader.pages:
        pages_text.append(page.extract_text() or "")
    return "\n".join(pages_text).strip()


def chunk_text(text: str, max_chars: int) -> List[str]:
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # try to break at sentence boundary
        slice_ = text[start:end]
        if end < len(text):
            last_period = slice_.rfind('.')
            if last_period != -1 and last_period > len(slice_) * 0.4:
                end = start + last_period + 1
                slice_ = text[start:end]
        chunks.append(slice_.strip())
        start = end
    return [c for c in chunks if c]


def _convert_examples(raw_examples: List[Dict[str, Any]]) -> Optional[List[Any]]:
    """Convert examples to ExampleData objects that LangExtract expects."""
    if not raw_examples or lx is None or ExampleData is None or Extraction is None:
        return None
    
    converted = []
    for ex in raw_examples:
        input_text = ex.get("input", "")
        output_data = ex.get("output", {})
        
        # Convert output beliefs to Extraction objects
        extractions = []
        if isinstance(output_data, dict):
            for key, value in output_data.items():
                if isinstance(value, list):
                    for belief in value:
                        if isinstance(belief, str):
                            # Create an extraction for each belief
                            extractions.append(Extraction(
                                extraction_class="belief",
                                extraction_text=belief,
                                attributes={"source_key": key}
                            ))
        
        # Create ExampleData object
        example_data = ExampleData(
            text=input_text,
            extractions=extractions
        )
        converted.append(example_data)
    
    return converted


def run_extraction(full_text: str, prompt: str, examples: List[Dict[str, Any]], model_id: str, per_chunk: bool, chunk_chars: int) -> Dict[str, Any]:
    if lx is None:
        raise RuntimeError("langextract not installed. Install with pip install langextract")
    lx_examples = _convert_examples(examples)

    if per_chunk:
        chunks = chunk_text(full_text, chunk_chars)
    else:
        chunks = [full_text]

    aggregated: List[str] = []
    provenance: List[Dict[str, Any]] = []
    target_key_candidates = set()

    for idx, chunk in enumerate(chunks):
        # Use the converted examples with structured extraction
        result = lx.extract(
            text_or_documents=chunk,
            prompt_description="Extract beliefs about non-judgmental awareness as individual extraction objects.",
            examples=lx_examples,  # type: ignore
            model_id=model_id,
            api_key=OPENAI_API_KEY,
            fence_output=False,  # Disable fence output for structured extraction
            use_schema_constraints=True  # Enable schema constraints for structured extraction
        )
        # Handle structured extraction results
        parsed: Optional[Dict[str, Any]] = None
        beliefs_from_extractions = []
        
        # Try to extract from the result safely
        try:
            # Check if result is iterable and try to convert to list
            if hasattr(result, '__iter__') and not isinstance(result, str):
                try:
                    result_items = list(result)  # type: ignore
                    if result_items:
                        first_doc = result_items[0]
                        if hasattr(first_doc, 'extractions'):
                            for extraction in first_doc.extractions:  # type: ignore
                                if hasattr(extraction, 'extraction_text'):
                                    beliefs_from_extractions.append(extraction.extraction_text)
                except:
                    pass
            
            # If that didn't work, try direct access
            if not beliefs_from_extractions and hasattr(result, 'extractions'):
                try:
                    extractions = getattr(result, 'extractions', [])
                    for extraction in extractions:
                        if hasattr(extraction, 'extraction_text'):
                            beliefs_from_extractions.append(extraction.extraction_text)
                except:
                    pass
            
            if beliefs_from_extractions:
                parsed = {"BeliefsAboutNonJudgement": beliefs_from_extractions}
                
        except Exception as e:
            print(f"Extraction processing failed: {e}")
        if not parsed:
            continue
        # Accept any first list-of-strings value
        for k, v in parsed.items():
            if isinstance(v, list) and all(isinstance(i, str) for i in v):
                target_key_candidates.add(k)
                for belief in v:
                    norm = belief.strip()
                    if norm and norm not in aggregated:
                        aggregated.append(norm)
                        provenance.append({
                            "belief": norm,
                            "chunk_index": idx,
                            "approx_char_range": [0, len(chunk)],
                            "source_key": k
                        })
                break  # only first suitable key per chunk
    target_key = sorted(target_key_candidates, key=lambda s: len(s))[:1]
    key_name = target_key[0] if target_key else "BeliefsAboutNonJudgement"
    return {
        key_name: aggregated,
        "meta": {
            "total_beliefs": len(aggregated),
            "chunks": len(chunks),
            "model": model_id,
            "chunking": per_chunk,
            "chunk_char_limit": chunk_chars if per_chunk else None
        },
        "provenance": provenance
    }


with st.sidebar:
    st.subheader("Configuration")

    # get openai key from the user and save in the session state
    openai_key = st.text_input("OpenAI API Key", type="password")
    if openai_key:
        st.session_state.openai_key = openai_key
        OPENAI_API_KEY = openai_key

    prompt_text, examples_data = load_prompt_and_examples()
    show_config = st.checkbox("Show prompt & examples", value=False)
    # model_id = st.text_input("Model ID", value=DEFAULT_MODEL, help="OpenAI model (chat) to use.")
    model_id = st.selectbox("Model", options=["gpt-4o", "gpt-4o-mini", "o4-mini-2025-04-16"], index=0, help="OpenAI model (chat) to use.")
    chunking = st.checkbox("Enable chunking", value=True, help="Chunk long documents before extraction.")
    chunk_chars = st.slider("Chunk size (chars)", 2000, 12000, 6000, 500, disabled=not chunking)
    max_preview = st.slider("Preview chars", 500, 4000, 1200, 100)
    if show_config:
        # st.markdown("**Prompt**")
        # st.code(prompt_text, language="markdown")
        # st.markdown("**Examples**")
        # st.code(json.dumps(examples_data[:2], ensure_ascii=False, indent=2) + ("\n…" if len(examples_data) > 2 else ""), language="json")
        # adding promt in text area which can be updated 
        prompt = st.text_area("**Prompt**", value=prompt_text, height=200)

        # adding examples in text area which can be updated
        examples = st.text_area("**Examples**", value=json.dumps(examples_data[:2], ensure_ascii=False, indent=2) + ("\n…" if len(examples_data) > 2 else ""), height=200)
        if examples:
            examples_data = json.loads(examples)

    if not OPENAI_API_KEY:
        st.warning("OPENAI_API_KEY not set in environment.")


tab_text, tab_file = st.tabs(["Paste Text", "Upload File (PDF/TXT)"])

input_text = ""
with tab_text:
    input_text = st.text_area("Transcript / Document Text", height=320, placeholder="Paste long-form meditation transcript or teachings…")

with tab_file:
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    if uploaded is not None:
        if uploaded.type == "application/pdf":
            try:
                input_text = read_pdf_to_text(uploaded.read())
            except Exception as e:  # pragma: no cover
                st.error(f"PDF read failed: {e}")
        else:
            input_text = uploaded.read().decode("utf-8", errors="ignore")
        st.info(f"Loaded {len(input_text):,} characters from file.")
        if len(input_text) > max_preview:
            with st.expander("File text preview"):
                st.text(input_text[:max_preview] + "\n…")


col_run, col_clear = st.columns([1,1])
run = col_run.button("🚀 Extract Beliefs", type="primary")
clear = col_clear.button("🧹 Clear")
if clear:
    try:
        st.rerun()
    except AttributeError:  # fallback older Streamlit
        st.experimental_rerun()  # type: ignore

if run:
    if not input_text.strip():
        st.error("Please provide text (paste or upload).")
    elif lx is None:
        st.error("langextract not installed. Install it and restart: pip install langextract")
    else:
        with st.spinner("Extracting beliefs… this can take a bit for long texts"):
            try:
                output = run_extraction(input_text, prompt_text, examples_data, model_id, chunking, chunk_chars)
            except Exception as e:
                st.error(f"Extraction failed: {e}")
            else:
                beliefs_key = next((k for k in output.keys() if k not in ("meta", "provenance") and isinstance(output[k], list)), "BeliefsAboutNonJudgement")
                beliefs: List[str] = output.get(beliefs_key, [])  # type: ignore
                meta = output.get("meta", {})
                provenance = output.get("provenance", [])

                st.success(f"Extracted {len(beliefs)} beliefs")
                st.subheader("Beliefs")
                filter_text = st.text_input("Filter", placeholder="Type to filter beliefs…")
                filtered = [b for b in beliefs if filter_text.lower() in b.lower()] if filter_text else beliefs
                st.write(f"Showing {len(filtered)} / {len(beliefs)}")
                for i, belief in enumerate(filtered, start=1):
                    with st.expander(f"{i}. {belief[:80]}{'…' if len(belief) > 80 else ''}"):
                        st.write(belief)
                        prov = [p for p in provenance if p["belief"] == belief]
                        if prov:
                            st.caption(f"Source chunk(s): {', '.join(str(p['chunk_index']) for p in prov)}")
                st.subheader("Summary")
                st.json(meta)

                # Download
                st.download_button(
                    "⬇️ Download JSON",
                    data=json.dumps(output, ensure_ascii=False, indent=2),
                    file_name="belief_extraction.json",
                    mime="application/json",
                    use_container_width=True
                )

                # Simple stats
                avg_len = sum(len(b) for b in beliefs)/len(beliefs) if beliefs else 0
                st.metric("Avg belief length (chars)", f"{avg_len:.1f}")
                st.metric("Chunks processed", meta.get("chunks", 1))
                st.metric("Model", meta.get("model", model_id))

st.markdown("---")
st.caption("Powered by LangExtract + OpenAI. Configure prompt & examples in config/.")
