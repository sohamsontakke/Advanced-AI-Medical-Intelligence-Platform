import { useRef, useState } from "react";

export default function UploadPanel({ onSubmit, loading }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  function handleFile(f) {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
  }

  return (
    <div className="panel">
      <div
        className={`dropzone ${dragging ? "drag" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFile(e.dataTransfer.files?.[0]);
        }}
      >
        {preview ? (
          <img src={preview} alt="Selected X-ray" className="preview-thumb" />
        ) : (
          <>
            <div className="dropzone-label">DROP KNEE X-RAY OR CLICK TO BROWSE</div>
            <div className="dropzone-sub">JPG, PNG, or BMP — single knee radiograph, AP view preferred</div>
          </>
        )}
      </div>
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.bmp"
        style={{ display: "none" }}
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
      <button className="primary" disabled={!file || loading} onClick={() => onSubmit(file)}>
        {loading ? "ANALYZING…" : "RUN SEVERITY ANALYSIS"}
      </button>
    </div>
  );
}
