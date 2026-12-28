# RAG Application Using Gemini AI

A Streamlit app that answers questions about a PDF you upload. It reads the PDF, embeds its pages, keeps them in a FAISS index, and sends the most relevant page to Gemini together with your question.

![The app after a PDF has been processed](screenshot.png)

## What it does

1. You upload a PDF with `st.file_uploader`.
2. The file is written to a `tempfile` so a PDF loader can read it from disk.
3. `PyPDFLoader` turns the PDF into a list of pages, one document per page.
4. `SentenceTransformer('all-MiniLM-L6-v2')` encodes every page into a 384-number vector.
5. The vectors go into a FAISS `IndexFlatL2`, a flat index that searches by straight-line distance.
6. When you ask a question, the question is encoded with the same model, `index.search` returns the nearest page, and that page is pasted into the prompt as context.
7. `Generate_Text` sends the prompt to Gemini and the answer is shown in the chat.

The chat itself works like any Streamlit chat: every message is appended to `st.session_state.messages` and redrawn with `st.chat_message`, so the conversation stays on screen after each rerun.

## Retrieval, in plain terms

`all-MiniLM-L6-v2` is a small sentence-transformer: it maps a piece of text to a vector so that texts with similar meaning end up close together. The app encodes each page once and keeps the vectors in FAISS. A question is encoded the same way, and the page whose vector is nearest is the one that gets sent to the model.

With `k = 1` the app sends a single page as context. Raise `k` to send more pages, at the cost of a longer prompt.

## The model and the SDK

`gemini-helium` is the fast, high-volume Gemini model. To use a different one, change the model name inside `Generate_Text`; the model codes are listed on the [Gemini models page](https://ai.google.dev/gemini-api/docs/models).

This uses the current `google-genai` SDK. The older `google.generativeai` package reached end of life on 30 November 2025 and the `models/gemini-1.5-flash` model was retired, so the two calls that talk to Google look slightly different from older tutorials:

| Old | Now |
| --- | --- |
| `genai.configure(api_key=api)` | `client = genai.Client(api_key=api)` |
| `genai.GenerativeModel('models/gemini-1.5-flash')` then `model.generate_content(text)` | `client.models.generate_content(model='gemini-helium', contents=text)` |

## The API key

The key is never written in the code. The app reads it in this order:

1. `.streamlit/secrets.toml`: copy `secrets.example.toml` to `.streamlit/secrets.toml` and put your key in it.
2. the `GOOGLE_API_KEY` environment variable.

If neither is set, the app shows `Your API is Not Found` instead of crashing.

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). Both `.streamlit/secrets.toml` and `.env` are in `.gitignore`, so a key you put there is never committed.

## The database

The app keeps a small history in SQLite, in `rag_history.db` next to `Rag.py`. The file is created on the first run and it is in `.gitignore`, so the history stays on your machine. `db.py` holds the connection and the queries, and `Rag.py` calls it.

Two tables:

| Table | Columns | What it holds |
| --- | --- | --- |
| `documents` | `id`, `filename`, `page_count`, `uploaded_at` | one row for each PDF you upload |
| `questions` | `id`, `document_id`, `question`, `asked_at` | one row for each question, with `document_id` pointing at the PDF it was asked about |

`document_id` is a foreign key: it holds the `id` of a row in `documents`. SQLite does not enforce foreign keys unless the connection asks for it, so `db.py` runs `PRAGMA foreign_keys = ON` every time it opens the database.

The sidebar runs four queries.

1. Every PDF, newest first:

```sql
SELECT id, filename, page_count, uploaded_at
FROM documents
ORDER BY uploaded_at DESC, id DESC;
```

2. The questions of one PDF:

```sql
SELECT question, asked_at
FROM questions
WHERE document_id = ?
ORDER BY asked_at;
```

3. The last ten questions, each one with the name of its PDF:

```sql
SELECT q.question, q.asked_at, d.filename
FROM questions AS q
JOIN documents AS d ON d.id = q.document_id
ORDER BY q.asked_at DESC, q.id DESC
LIMIT 10;
```

4. How many questions each PDF got, the busiest first:

```sql
SELECT d.filename, COUNT(q.id) AS question_count
FROM documents AS d
LEFT JOIN questions AS q ON q.document_id = d.id
GROUP BY d.id, d.filename
ORDER BY question_count DESC;
```

The `?` in the second query is a placeholder. The value is passed to SQLite separately, so text typed by the user can never be read as SQL. That is what protects the app from SQL injection.

A PDF is inserted once: Streamlit reruns the whole script on every click, so the app keeps the last file name in `st.session_state` and only inserts a row when the name changes.

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`sentence-transformers` pulls in PyTorch, so the install is a few hundred MB. The first question also downloads the embedding model, about 90 MB, which is then cached on disk.

## Run

```bash
streamlit run Rag.py
```

Upload a PDF, wait for `PDF Processed Successfully.`, then type your question in the chat box at the bottom.

## Example

With a three-page employee handbook uploaded and the question:

> How many days of annual leave do I get?

the nearest page is the leave section, so the model receives:

> Annual leave. Full-time employees receive 25 days of paid annual leave per calendar year, in addition to public holidays. Leave accrues monthly at 2.08 days per month. Up to 5 unused days may be carried over into the following year and must be taken before 31 March.

and answers from that page: 25 days, plus public holidays.

## Files

| File | What it is |
| --- | --- |
| `Rag.py` | the app |
| `db.py` | the SQLite history: the two tables and the four queries |
| `requirements.txt` | google-genai, streamlit, faiss-cpu, sentence-transformers, langchain-community, pypdf |
| `secrets.example.toml` | the shape of the secrets file, with a placeholder key |
| `screenshot.png` | the app after a PDF has been processed |

## Notes

- Retrieval is per page, with no chunking. A page is the smallest unit, so a dense 40-page report gives the model one whole page as context. Splitting pages into overlapping chunks before embedding is the next step for long documents.
- The index is rebuilt on every rerun, because Streamlit reruns the whole script on each interaction and the PDF is re-embedded each time. `@st.cache_resource` on the loading and embedding step fixes that.
- The temporary copy of the uploaded PDF is never deleted (`delete=False` keeps it on disk).
- API errors are not handled yet, so a wrong key or a quota error appears as a Streamlit exception.
- The history is local: `rag_history.db` is not committed, so a fresh clone starts with an empty history.
- `k = 1` means one page only. If the answer spans two pages, it will be missed.

## License

MIT, see [LICENSE](LICENSE).
