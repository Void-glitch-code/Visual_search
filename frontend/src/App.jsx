import { useEffect, useRef, useState } from "react";
import axios from "axios";
import {
  ArrowDownRight,
  ArrowRight,
  Check,
  ChevronDown,
  CircleAlert,
  Clock3,
  Image as ImageIcon,
  LoaderCircle,
  ScanSearch,
  Search,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  X,
} from "lucide-react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";
const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getErrorMessage(error) {
  const detail = error.response?.data?.detail;

  if (typeof detail === "string") return detail;

  if (detail && typeof detail === "object") {
    // Support structured validation responses without assuming a specific schema.
    return (
      detail.message ||
      detail.reason ||
      detail.detail ||
      "This image was rejected by the footwear relevance check."
    );
  }

  if (error.code === "ECONNABORTED") {
    return "The search took too long. Please try again.";
  }

  if (!error.response) {
    return "Could not reach the search API. Make sure the FastAPI server is running.";
  }

  return "Something went wrong while searching. Please try again.";
}

function similarityPercent(value) {
  const score = Number(value);
  if (!Number.isFinite(score)) return null;
  return `${(score * 100).toFixed(1)}%`;
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [results, setResults] = useState([]);
  const [topK, setTopK] = useState(10);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [searched, setSearched] = useState(false);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);
  const previewUrlRef = useRef(null);

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    };
  }, []);

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!ACCEPTED_TYPES.includes(selectedFile.type)) {
      setError("Use a JPG, PNG or WEBP image.");
      return;
    }

    if (selectedFile.size > MAX_FILE_SIZE) {
      setError("Your image is larger than 10 MB. Choose a smaller file.");
      return;
    }

    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);

    const nextPreview = URL.createObjectURL(selectedFile);
    previewUrlRef.current = nextPreview;
    setPreview(nextPreview);
    setFile(selectedFile);
    setResults([]);
    setError("");
    setSearched(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    selectFile(event.dataTransfer.files?.[0]);
  };

  const handleSearch = async (event) => {
    event?.preventDefault();

    if (!file || loading) {
      if (!file) setError("Choose an image before starting your search.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    setError("");
    setResults([]);
    setSearched(false);

    try {
      const response = await axios.post(
        `${API_BASE}/api/v1/search`,
        formData,
        {
          params: { top_k: topK },
          timeout: 120000,
        }
      );

      const returnedResults = Array.isArray(response.data?.results)
        ? response.data.results
        : [];

      setResults(returnedResults);
      setSearched(true);
    } catch (err) {
      setError(getErrorMessage(err));
      setSearched(true);
    } finally {
      setLoading(false);
    }
  };

  const clearSearch = () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }

    setPreview(null);
    setFile(null);
    setResults([]);
    setError("");
    setSearched(false);
    setDragging(false);

    if (inputRef.current) inputRef.current.value = "";
  };

  const openPicker = () => inputRef.current?.click();

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />

      <header className="navbar">
        <a className="brand" href="/" aria-label="Visual Search home">
          <span className="brand-mark"><ScanSearch size={21} strokeWidth={2.1} /></span>
          <span className="brand-name">VISUAL<span>SEARCH</span></span>
        </a>

        <div className="nav-right">
          <div className="api-indicator">
            <span className="status-dot" />
            <span>LOCAL API</span>
          </div>
          <span className="nav-divider" />
          <span className="nav-version">ENGINE <b>01</b></span>
        </div>
      </header>

      <main>
        <section className="hero main-width">
          <div className="hero-copy">
            <div className="eyebrow"><span /> VISUAL DISCOVERY, REIMAGINED</div>
            <h1>See it.<br /><em>Find its match.</em></h1>
            <p className="hero-description">
              Search a collection of 50,000+ footwear images with visual
              embeddings. No keywords. Just the image.
            </p>
            <div className="hero-meta">
              <span><Sparkles size={14} /> CLIP-powered retrieval</span>
              <span className="meta-separator" />
              <span><ShieldCheck size={14} /> Footwear-aware validation</span>
            </div>
          </div>

          <div className="hero-art" aria-hidden="true">
            <div className="art-orbit orbit-one" />
            <div className="art-orbit orbit-two" />
            <div className="art-core">
              <ScanSearch size={74} strokeWidth={1.05} />
            </div>
            <div className="art-tag tag-top"><span className="tag-dot" /> IMAGE → VECTOR</div>
            <div className="art-tag tag-bottom">512-D EMBEDDINGS <ArrowDownRight size={14} /></div>
            <div className="art-cross cross-one">+</div>
            <div className="art-cross cross-two">+</div>
          </div>
        </section>

        <section className="workspace main-width" aria-labelledby="workspace-title">
          <div className="section-topline">
            <div>
              <span className="section-index">01 / INPUT</span>
              <h2 id="workspace-title">Start with an image.</h2>
            </div>
            <span className="section-note">YOUR REFERENCE IMAGE</span>
          </div>

          <div className="search-panel">
            <div
              className={`upload-zone ${file ? "has-file" : ""} ${dragging ? "is-dragging" : ""}`}
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
              }}
              onDrop={handleDrop}
              onClick={() => !file && openPicker()}
              onKeyDown={(event) => {
                if (!file && (event.key === "Enter" || event.key === " ")) {
                  event.preventDefault();
                  openPicker();
                }
              }}
              role={!file ? "button" : undefined}
              tabIndex={!file ? 0 : undefined}
              aria-label={!file ? "Choose or drop an image" : "Selected image preview"}
            >
              <input
                ref={inputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                hidden
                onChange={(event) => {
                  selectFile(event.target.files?.[0]);
                  event.target.value = "";
                }}
              />

              {preview ? (
                <div className="preview-layout">
                  <div className="preview-image-wrap">
                    <img src={preview} alt="Selected reference" />
                    <span className="preview-check"><Check size={14} /></span>
                  </div>
                  <div className="preview-copy">
                    <span className="preview-kicker">REFERENCE SELECTED</span>
                    <h3>{file?.name}</h3>
                    <p>{file ? formatBytes(file.size) : ""} <span>·</span> Ready to search</p>
                    <button type="button" className="change-image" onClick={(event) => {
                      event.stopPropagation();
                      openPicker();
                    }}>
                      Change image <ArrowRight size={14} />
                    </button>
                  </div>
                  <button type="button" className="remove-image" aria-label="Remove image" onClick={(event) => {
                    event.stopPropagation();
                    clearSearch();
                  }}>
                    <X size={17} />
                  </button>
                </div>
              ) : (
                <div className="upload-content">
                  <div className="upload-symbol"><UploadCloud size={27} strokeWidth={1.6} /></div>
                  <h3>Drop your image here</h3>
                  <p>or <button type="button" onClick={(event) => { event.stopPropagation(); openPicker(); }}>browse files</button> on your device</p>
                  <div className="file-specs">
                    <span>JPG</span><span>PNG</span><span>WEBP</span><i /> <span>UP TO 10 MB</span>
                  </div>
                </div>
              )}
            </div>

            <div className="panel-bottom">
              <div className="result-setting">
                <label htmlFor="topK">RESULTS</label>
                <div className="select-wrap">
                  <select id="topK" value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
                    <option value={5}>Top 5 matches</option>
                    <option value={10}>Top 10 matches</option>
                    <option value={20}>Top 20 matches</option>
                    <option value={50}>Top 50 matches</option>
                  </select>
                  <ChevronDown size={15} />
                </div>
              </div>

              <button className="search-button" onClick={handleSearch} disabled={!file || loading}>
                {loading ? <LoaderCircle className="spin" size={18} /> : <Search size={18} />}
                <span>{loading ? "Searching collection" : "Find similar images"}</span>
                {!loading && <ArrowRight size={17} />}
              </button>
            </div>

            {error && (
              <div className="error-message" role="alert">
                <CircleAlert size={18} />
                <div><strong>Search could not be completed</strong><span>{error}</span></div>
                <button type="button" aria-label="Dismiss error" onClick={() => setError("")}><X size={16} /></button>
              </div>
            )}
          </div>
        </section>

        <section className="results-section main-width" aria-live="polite">
          <div className="section-topline results-topline">
            <div>
              <span className="section-index">02 / RESULTS</span>
              <h2>Similar discoveries.</h2>
            </div>
            {results.length > 0 && (
              <span className="match-count">{String(results.length).padStart(2, "0")} MATCHES</span>
            )}
          </div>

          {loading ? (
            <div className="results-state loading-state">
              <div className="loading-visual"><LoaderCircle className="spin" size={27} /></div>
              <h3>Searching the collection</h3>
              <p>Encoding your image and finding the closest visual neighbours.</p>
              <div className="loading-track"><span /></div>
            </div>
          ) : results.length > 0 ? (
            <div className="results-grid">
              {results.map((item, index) => {
                const score = similarityPercent(item.similarity);
                const imageSrc = item.image_url?.startsWith("http")
                  ? item.image_url
                  : `${API_BASE}${item.image_url || ""}`;

                return (
                  <article className="result-card" key={item.image_path || `${item.image_url}-${index}`}>
                    <div className="result-image">
                      {item.image_url ? (
                        <img
                          src={imageSrc}
                          alt={`${item.metadata?.brand || "Footwear"} ${item.metadata?.subcategory || "result"}`}
                          loading="lazy"
                        />
                      ) : (
                        <div className="image-unavailable"><ImageIcon size={26} /><span>IMAGE UNAVAILABLE</span></div>
                      )}
                      <span className="rank-badge">#{String(index + 1).padStart(2, "0")}</span>
                      {score && <span className="score-pill">{score} match</span>}
                    </div>
                    <div className="result-details">
                      <div className="result-brand">{item.metadata?.brand || "Unbranded"}</div>
                      <div className="result-category">
                        {[item.category, item.metadata?.subcategory].filter(Boolean).join(" / ") || "Footwear"}
                      </div>
                      <div className="similarity-row">
                        <span>VISUAL SIMILARITY</span>
                        <strong>{score || "—"}</strong>
                      </div>
                      {score && (
                        <div className="score-track"><span style={{ width: score }} /></div>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            <div className="results-state">
              <div className="state-icon">{searched ? <Clock3 size={25} /> : <ImageIcon size={25} />}</div>
              <h3>{searched ? "No matching images returned" : "Your next discovery starts here."}</h3>
              <p>
                {searched
                  ? "Try another reference image or adjust the number of results."
                  : "Upload a footwear image above. Your closest visual matches will appear here."}
              </p>
            </div>
          )}
        </section>
      </main>

      <footer className="footer main-width">
        <a className="footer-brand" href="/">VISUAL<span>SEARCH</span></a>
        <span>BUILT WITH CLIP <i /> FASTAPI <i /> PGVECTOR</span>
        <span className="footer-caption">VISUAL RETRIEVAL SYSTEM · 2026</span>
      </footer>
    </div>
  );
}

export default App;
