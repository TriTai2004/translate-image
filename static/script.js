const API_BASE = "http://127.0.0.1:8000";
// const API_BASE = "https://unconniving-jacinto-psychologically.ngrok-free.dev";

const fileInput = document.getElementById("fileInput");
const uploadArea = document.getElementById("uploadArea");
const langSelect = document.getElementById("langSelect");
const srcLangSelect = document.getElementById("srcLangSelect");
const modelSelect = document.getElementById("modelSelect");
const submitBtn = document.getElementById("submitBtn");

const previewImg = document.getElementById("previewImg");
const resultImg = document.getElementById("resultImg");
const statusDiv = document.getElementById("status");
const downloadBtn = document.getElementById("downloadBtn");

let selectedFile = null;
let isProcessing = false;
let resultBlob = null;

// ===== File Upload Events =====
uploadArea.addEventListener("click", () => fileInput.click());

// Drag & Drop
uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadArea.style.backgroundColor = "#e8f5e9";
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.style.backgroundColor = "transparent";
});

uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadArea.style.backgroundColor = "transparent";

    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
        selectedFile = file;
        handleFileSelected(file);
    } else {
        statusDiv.innerText = " Please select an image file";
    }
});

// Select file
fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) {
        selectedFile = file;
        handleFileSelected(file);
    }
});

function handleFileSelected(file) {
    previewImg.src = URL.createObjectURL(file);
    statusDiv.innerText = ` Selected: ${file.name}`;
    submitBtn.disabled = false;

    downloadBtn.style.display = "none";
    resultImg.src = "";
    resultBlob = null;
}

// ===== Submit =====
submitBtn.addEventListener("click", async () => {

    downloadBtn.style.display = "none";
    resultImg.src = "";
    resultBlob = null;
    if (!selectedFile) {
        statusDiv.innerText = " Please select an image first";
        return;
    }

    if (isProcessing) {
        statusDiv.innerText = " Already processing...";
        return;
    }

    const lang = langSelect.value;
    const srcLang = srcLangSelect.value;
    const model = modelSelect.value;

    statusDiv.innerText = " Uploading & Processing...";
    submitBtn.disabled = true;
    isProcessing = true;

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("target_lang", lang);
    formData.append("src_lang", srcLang);
    formData.append("model", model);

    try {
        const res = await fetch(`${API_BASE}/translate-image/`, {
            method: "POST",
            body: formData
        });

        if (!res.ok) {
            throw new Error("Upload failed");
        }

        const blob = await res.blob();
        resultBlob = blob;

        const imageUrl = URL.createObjectURL(blob);
        resultImg.src = imageUrl;

        statusDiv.innerText = " Done! Image translated successfully.";
        downloadBtn.style.display = "inline-block";

    } catch (err) {
        console.error(err);
        statusDiv.innerText = " Error: " + err.message;
    } finally {
        submitBtn.disabled = false;
        isProcessing = false;
    }
});

// ===== Download =====
downloadBtn.addEventListener("click", () => {
    if (!resultBlob) {
        statusDiv.innerText = " No image to download";
        return;
    }

    const url = URL.createObjectURL(resultBlob);

    const a = document.createElement("a");
    a.href = url;

    let filename = "translated.png";
    if (selectedFile?.name) {
        const original = selectedFile.name.split(".")[0];
        filename = original + "_translated.png";
    }

    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);

    URL.revokeObjectURL(url);
});