
import { useEffect, useRef, useState } from "react";
import axios from "axios";
import {
  Search,
  Upload,
  Image as ImageIcon,
  X,
  LoaderCircle,
  ArrowUpRight,
  ScanSearch,
  Footprints,
} from "lucide-react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [results, setResults] = useState([]);
  const [topK, setTopK] = useState(10);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [searched, setSearched] = useState(false);
  const inputRef = useRef(null);
  const previewUrlRef = useRef(null);

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    };
  }, []);

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!selectedFile.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setError("Image size must not exceed 10 MB.");
      return;
    }

    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = URL.createObjectURL(selectedFile);
    setPreview(previewUrlRef.current);
    setFile(selectedFile);
    setResults([]);
    setError("");
    setSearched(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    selectFile(event.dataTransfer.files?.[0]);
  };

  const handleSearch = async (event) => {
    event.preventDefault();

    if (!file) {
      setError("Upload an image before starting your search.");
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

      setResults(response.data.results);
      setSearched(true);
    } catch (err) {
      const detail = err.response?.data?.detail;
      setError(
        typeof detail === "string"
          ? detail
          : "Search failed. Check that the FastAPI server is running."
      );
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
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <div className="app-shell">
      <header className="navbar">
        <a className="brand" href="/">
          <span className="brand-icon">
            <ScanSearch size={21} />
          </span>
          <span>VISUAL<span className="brand-accent">SEARCH</span></span>
        </a>

        <div className="nav-status">
          <span className="status-dot" />
          CLIP ENGINE
          <span className="nav-divider" />
          <span className="nav-version">v1.0</span>
        </div>
      </header>

      <main className="main-content">
        <section className="hero-section">
          <div className="eyebrow">
            <span className="eyebrow-line" />
            AI-POWERED IMAGE RETRIEVAL
          </div>

          <h1>
            Find what you see.
            <br />
            <span className="heading-accent">Discover what's similar.</span>
          </h1>

          <p className="hero-description">
            Upload a footwear image and let our CLIP-powered search engine
            find visually similar products across 50,000+ images.
          </p>
        </section>

        <section className="search-panel">
          <div className="panel-heading">
            <div>
              <span className="section-label">01 / IMAGE INPUT</span>
              <h2>Upload your reference</h2>
            </div>
            {file && (
              <button className="text-button" onClick={clearSearch}>
                <X size={15} /> Clear
              </button>
            )}
          </div>

          <div
            className={`upload-zone ${file ? "has-file" : ""}`}
            onDragOver={(event) => event.preventDefault()}
            onDrop={handleDrop}
            onClick={() => !file && inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !file) inputRef.current?.click();
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              hidden
              onChange={(event) => selectFile(event.target.files?.[0])}
            />

            {preview ? (
              <div className="preview-container">
                <img src={preview} alt="Uploaded footwear reference" />
                <div className="preview-info">
                  <ImageIcon size={16} />
                  <span>{file.name}</span>
                </div>
              </div>
            ) : (
              <div className="upload-prompt">
                <div className="upload-icon">
                  <Upload size={25} />
                </div>
                <h3>Drop your image here</h3>
                <p>or <span>browse files</span> from your device</p>
                <div className="file-specs">
                  <span>JPG</span>
                  <span>PNG</span>
                  <span>WEBP</span>
                  <span>MAX 10 MB</span>
                </div>
              </div>
            )}
          </div>

          <div className="search-controls">
            <div className="result-control">
              <label htmlFor="topK">RESULTS TO RETURN</label>
              <select
                id="topK"
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
              >
                <option value={5}>Top 5</option>
                <option value={10}>Top 10</option>
                <option value={20}>Top 20</option>
                <option value={50}>Top 50</option>
              </select>
            </div>

            <button
              className="search-button"
              onClick={handleSearch}
              disabled={!file || loading}
            >
              {loading ? (
                <>
                  <LoaderCircle className="spin" size={18} />
                  Searching...
                </>
              ) : (
                <>
                  <Search size={18} />
                  Find similar images
                  <ArrowUpRight size={17} />
                </>
              )}
            </button>
          </div>

          {error && <div className="error-message">{error}</div>}
        </section>

        <section className="results-section">
          <div className="results-heading">
            <div>
              <span className="section-label">02 / RETRIEVAL OUTPUT</span>
              <h2>Similar images</h2>
            </div>
            {results.length > 0 && (
              <span className="result-count">
                {results.length} MATCHES
              </span>
            )}
          </div>

          {loading ? (
            <div className="empty-state">
              <LoaderCircle className="spin loading-icon" size={32} />
              <h3>Searching the collection</h3>
              <p>Generating embeddings and retrieving nearest neighbours.</p>
            </div>
          ) : results.length > 0 ? (
            <div className="results-grid">
              {results.map((item, index) => (
                <article className="result-card" key={item.image_path}>
                  <div className="result-image">
                    <img
                      src={`${API_BASE}${item.image_url}`}
                      alt={`${item.metadata?.brand || "Footwear"} result`}
                      loading="lazy"
                    />
                    <span className="rank-badge">
                      #{String(index + 1).padStart(2, "0")}
                    </span>
                  </div>

                  <div className="result-details">
                    <div className="result-brand">
                      {item.metadata?.brand || "Unknown brand"}
                    </div>
                    <div className="result-category">
                      {item.category} / {item.metadata?.subcategory || "Footwear"}
                    </div>
                    <div className="similarity-row">
                      <span>SIMILARITY</span>
                      <strong>{Number(item.similarity).toFixed(4)}</strong>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">
                {searched ? <Footprints size={29} /> : <ImageIcon size={29} />}
              </div>
              <h3>{searched ? "No results found" : "Your results will appear here"}</h3>
              <p>
                {searched
                  ? "Try another reference image."
                  : "Upload a footwear image and start a visual similarity search."}
              </p>
            </div>
          )}
        </section>

        <footer className="footer">
          <span>VISUAL SEARCH SYSTEM</span>
          <span>POWERED BY CLIP · FASTAPI · PGVECTOR</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
