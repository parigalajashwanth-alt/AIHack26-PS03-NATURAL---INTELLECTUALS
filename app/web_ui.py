"""Self-contained accessible HTML UI for the FastAPI KYC service."""

from __future__ import annotations

from html import escape


def render_home_html(nonce: str, sample_names: list[str]) -> str:
    """Render the interactive KYC verification web page protected by a CSP nonce."""
    safe_nonce = escape(nonce, quote=True)
    if sample_names:
        sample_options = "\n".join(
            f'<option value="{escape(name, quote=True)}">{escape(name)}</option>'
            for name in sample_names
        )
    else:
        sample_options = '<option value="">No bundled samples available</option>'

    sample_disabled = "" if sample_names else " disabled"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PS-03 Intelligent KYC Document Processing</title>
  <style nonce="{safe_nonce}">
    :root {{
      color-scheme: light;
      --bg-page: #f4f6f9;
      --bg-card: #ffffff;
      --bg-subtle: #f8fafc;
      --text-primary: #0f172a;
      --text-secondary: #475569;
      --border-color: #cbd5e1;
      --accent: #1e3a5f;
      --accent-hover: #162c49;
      --ok-bg: #ecfdf5;
      --ok-fg: #166534;
      --warn-bg: #fef2f2;
      --warn-fg: #991b1b;
      --radius: 10px;
    }}

    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
      color: var(--text-primary);
      background: var(--bg-page);
    }}

    header {{
      background: var(--bg-card);
      border-bottom: 1px solid var(--border-color);
    }}

    .container {{
      max-width: 1080px;
      margin-inline: auto;
      padding: 1.25rem;
    }}

    .header-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
    }}

    h1 {{
      margin: 0;
      font-size: 1.45rem;
      font-weight: 700;
    }}

    .subtitle {{
      margin: 0.25rem 0 0;
      color: var(--text-secondary);
      font-size: 0.95rem;
    }}

    nav ul {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      list-style: none;
      margin: 0;
      padding: 0;
    }}

    nav a {{
      display: inline-flex;
      align-items: center;
      min-height: 44px;
      padding: 0.4rem 0.85rem;
      border: 1px solid var(--border-color);
      border-radius: 8px;
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
      background: var(--bg-card);
    }}

    nav a:hover {{
      background: var(--bg-subtle);
    }}

    :is(a, button, input, select, summary):focus-visible {{
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }}

    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 1.25rem;
      margin-block-end: 1.25rem;
    }}

    .card {{
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: var(--radius);
      padding: 1.25rem;
    }}

    .card h2 {{
      margin-top: 0;
      font-size: 1.12rem;
    }}

    .form-group {{
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      margin-block-end: 1rem;
    }}

    label {{
      font-weight: 600;
      font-size: 0.95rem;
    }}

    .hint {{
      color: var(--text-secondary);
      font-size: 0.88rem;
      margin: 0;
    }}

    input, select, button {{
      font: inherit;
      font-size: max(1rem, 1em);
      min-height: 44px;
      border-radius: 8px;
      box-sizing: border-box;
    }}

    input[type="file"], input[type="text"], select {{
      padding: 0.55rem 0.75rem;
      border: 1px solid #64748b;
      background: var(--bg-card);
      color: var(--text-primary);
      width: 100%;
    }}

    button {{
      padding: 0.6rem 1.1rem;
      border: 1px solid var(--accent);
      background: var(--accent);
      color: #ffffff;
      font-weight: 600;
      cursor: pointer;
    }}

    button:hover:not(:disabled) {{
      background: var(--accent-hover);
    }}

    button:disabled {{
      opacity: 0.65;
      cursor: wait;
    }}

    .status-banner {{
      padding: 0.85rem 1rem;
      border-radius: 8px;
      border: 1px solid var(--border-color);
      background: var(--bg-card);
      margin-block-end: 1.25rem;
    }}

    .status-banner[data-tone="error"] {{
      background: var(--warn-bg);
      color: var(--warn-fg);
      border-color: #fca5a5;
    }}

    .status-banner[data-tone="ok"] {{
      background: var(--ok-bg);
      color: var(--ok-fg);
      border-color: #86efac;
    }}

    .badge {{
      display: inline-block;
      padding: 0.2rem 0.65rem;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.85rem;
    }}

    .badge[data-status="AUTO_APPROVED"] {{
      background: var(--ok-bg);
      color: var(--ok-fg);
      border: 1px solid #86efac;
    }}

    .badge[data-status="NEEDS_REVIEW"] {{
      background: var(--warn-bg);
      color: var(--warn-fg);
      border: 1px solid #fca5a5;
    }}

    .badge[data-status="APPROVED"] {{
      background: var(--ok-bg);
      color: var(--ok-fg);
      border: 1px solid #86efac;
    }}

    .badge[data-status="REJECTED"] {{
      background: var(--warn-bg);
      color: var(--warn-fg);
      border: 1px solid #fca5a5;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      margin-block: 0.75rem;
    }}

    th, td {{
      text-align: start;
      padding: 0.55rem 0.6rem;
      border-bottom: 1px solid var(--border-color);
      vertical-align: top;
      font-size: 0.92rem;
    }}

    th {{
      background: var(--bg-subtle);
      font-weight: 700;
    }}

    .preview-img {{
      width: 100%;
      height: auto;
      border: 1px solid var(--border-color);
      border-radius: 8px;
      background: var(--bg-subtle);
      display: block;
    }}

    .summary-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 1rem;
      align-items: center;
      margin-block-end: 0.75rem;
    }}

    .hidden {{
      display: none;
    }}

    footer {{
      color: var(--text-secondary);
      font-size: 0.88rem;
      padding-block: 1rem 2rem;
    }}
  </style>
</head>
<body>
  <header>
    <div class="container header-row">
      <div>
        <h1>Intelligent KYC Document Processing (PS-03)</h1>
        <p class="subtitle">Team NATURAL---INTELLECTUALS · GPCET · CPU OCR, Validation, PII Masking &amp; Human Review</p>
      </div>
      <nav aria-label="API links">
        <ul>
          <li><a href="/docs">Open API Docs (/docs)</a></li>
          <li><a href="/health">Health Check</a></li>
          <li><a href="/api/v1/metrics">Benchmark Metrics</a></li>
        </ul>
      </nav>
    </div>
  </header>

  <main class="container">
    <div id="live-status" class="status-banner" role="status" aria-live="polite" data-tone="neutral">
      Upload a PNG/JPG KYC image or choose a built-in synthetic sample document to test extraction, validation, and PII masking.
    </div>

    <div class="grid">
      <section class="card" aria-labelledby="upload-heading">
        <h2 id="upload-heading">1. Upload KYC Image</h2>
        <form id="upload-form" method="post" action="/api/v1/web-process" enctype="multipart/form-data">
          <div class="form-group">
            <label for="doc-file">Document image (PNG, JPG, WEBP)</label>
            <input id="doc-file" name="file" type="file" accept="image/png,image/jpeg,image/webp" required aria-describedby="upload-help">
            <p id="upload-help" class="hint">Sensitive ID numbers are automatically masked in results and audit logs.</p>
          </div>
          <button id="upload-submit" type="submit">Process Document</button>
        </form>
      </section>

      <section class="card" aria-labelledby="sample-heading">
        <h2 id="sample-heading">2. Or Run Built-in Sample</h2>
        <form id="sample-form" method="post" action="/api/v1/web-process-sample">
          <div class="form-group">
            <label for="sample-select">Synthetic test image</label>
            <select id="sample-select" name="sample_name"{sample_disabled} aria-describedby="sample-help">
              {sample_options}
            </select>
            <p id="sample-help" class="hint">Includes clean, skewed, blurred, and invalid-checksum test documents.</p>
          </div>
          <button id="sample-submit" type="submit"{sample_disabled}>Run Selected Sample</button>
        </form>
      </section>
    </div>

    <section id="result-section" class="card hidden" aria-labelledby="result-heading">
      <h2 id="result-heading">Extraction &amp; Validation Result</h2>
      <div class="summary-strip">
        <span id="res-status-badge" class="badge"></span>
        <span id="res-meta"></span>
      </div>

      <div class="grid">
        <div>
          <h3>Extracted Fields (Masked PII)</h3>
          <table>
            <thead>
              <tr>
                <th scope="col">Field</th>
                <th scope="col">Masked Value</th>
                <th scope="col">Confidence</th>
                <th scope="col">Review Flag</th>
              </tr>
            </thead>
            <tbody id="fields-tbody"></tbody>
          </table>

          <h3>Validation &amp; Review Reasons</h3>
          <ul id="issues-list"></ul>
        </div>

        <div>
          <h3>Highlighted Document Regions</h3>
          <figure>
            <img id="annotated-preview" class="preview-img" alt="Processed document with color-coded extracted field boxes" width="900" height="600">
            <figcaption class="hint">Green boxes passed validation and confidence checks; red-orange boxes need human review.</figcaption>
          </figure>
        </div>
      </div>
    </section>
  </main>

  <footer class="container">
    FastAPI backend on CPU · Sensitive values are masked in UI, API responses, and audit logs · <a href="/docs">REST API Swagger UI</a>
  </footer>

  <script nonce="{safe_nonce}">
    const uploadForm = document.getElementById("upload-form");
    const sampleForm = document.getElementById("sample-form");
    const uploadBtn = document.getElementById("upload-submit");
    const sampleBtn = document.getElementById("sample-submit");
    const statusBox = document.getElementById("live-status");
    const resultSection = document.getElementById("result-section");
    const badge = document.getElementById("res-status-badge");
    const metaText = document.getElementById("res-meta");
    const fieldsBody = document.getElementById("fields-tbody");
    const issuesList = document.getElementById("issues-list");
    const previewImg = document.getElementById("annotated-preview");

    function setBanner(message, tone) {{
      statusBox.textContent = message;
      statusBox.dataset.tone = tone;
    }}

    function renderResult(payload) {{
      const doc = payload.document;
      resultSection.classList.remove("hidden");

      badge.textContent = doc.status;
      badge.dataset.status = doc.status;
      const ms = doc.timings_ms && typeof doc.timings_ms.total_ms === "number" ? doc.timings_ms.total_ms.toFixed(1) : "?";
      metaText.textContent = "Doc ID: " + doc.doc_id + " | Type: " + doc.doc_type + " (" + Math.round((doc.doc_type_confidence || 0) * 100) + "%) | OCR: " + doc.ocr_engine_used + " | Total: " + ms + " ms";

      fieldsBody.replaceChildren();
      const fieldOrder = ["name", "date", "id_number", "address"];
      for (const key of fieldOrder) {{
        const f = doc.fields ? doc.fields[key] : null;
        if (!f) continue;
        const tr = document.createElement("tr");

        const tdName = document.createElement("td");
        tdName.textContent = key;

        const tdVal = document.createElement("td");
        tdVal.textContent = f.masked_value || "<missing>";

        const tdConf = document.createElement("td");
        tdConf.textContent = typeof f.confidence === "number" ? (f.confidence * 100).toFixed(1) + "%" : "0%";

        const tdRev = document.createElement("td");
        tdRev.textContent = f.needs_review ? "Needs review" : "OK";

        tr.append(tdName, tdVal, tdConf, tdRev);
        fieldsBody.appendChild(tr);
      }}

      issuesList.replaceChildren();
      const reasons = Array.isArray(doc.review_reasons) ? doc.review_reasons : [];
      if (reasons.length === 0) {{
        const li = document.createElement("li");
        li.textContent = "No validation issues flagged.";
        issuesList.appendChild(li);
      }} else {{
        for (const reason of reasons) {{
          const li = document.createElement("li");
          li.textContent = String(reason);
          issuesList.appendChild(li);
        }}
      }}

      if (payload.annotated_image_data_url) {{
        previewImg.src = payload.annotated_image_data_url;
      }}
    }}

    uploadForm.addEventListener("submit", async (event) => {{
      event.preventDefault();
      const fileInput = document.getElementById("doc-file");
      if (!fileInput.files || !fileInput.files[0]) {{
        setBanner("Please choose an image file before processing.", "error");
        return;
      }}
      uploadBtn.disabled = true;
      setBanner("Running CPU preprocessing, OCR, extraction, and validation...", "neutral");
      try {{
        const body = new FormData(uploadForm);
        const resp = await fetch("/api/v1/web-process", {{ method: "POST", body }});
        const data = await resp.json();
        if (!resp.ok) {{
          throw new Error(data.detail || "Processing failed");
        }}
        renderResult(data);
        setBanner("Processed " + data.document.filename + " (" + data.document.status + ").", "ok");
      }} catch (err) {{
        setBanner("Error: " + err.message, "error");
      }} finally {{
        uploadBtn.disabled = false;
      }}
    }});

    sampleForm.addEventListener("submit", async (event) => {{
      event.preventDefault();
      const select = document.getElementById("sample-select");
      if (!select.value) return;
      sampleBtn.disabled = true;
      setBanner("Processing sample " + select.value + "...", "neutral");
      try {{
        const params = new URLSearchParams({{ sample_name: select.value }});
        const resp = await fetch("/api/v1/web-process-sample?" + params.toString(), {{ method: "POST" }});
        const data = await resp.json();
        if (!resp.ok) {{
          throw new Error(data.detail || "Sample processing failed");
        }}
        renderResult(data);
        setBanner("Processed sample " + select.value + " (" + data.document.status + ").", "ok");
      }} catch (err) {{
        setBanner("Error: " + err.message, "error");
      }} finally {{
        sampleBtn.disabled = false;
      }}
    }});
  </script>
</body>
</html>
"""
