// Global variables
let uploadedFiles = [];
let evaluationResults = null;

document.addEventListener('DOMContentLoaded', function () {
    initializeEventListeners();
    initializeTabs();
});

function initializeEventListeners() {
    // File upload handling
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const evaluateBtn = document.getElementById('evaluateBtn');
    const createAnswerKeyBtn = document.getElementById('createAnswerKeyBtn');
    const downloadJsonBtn = document.getElementById('downloadJsonBtn');
    const downloadCsvBtn = document.getElementById('downloadCsvBtn');

    if (uploadArea) {
        uploadArea.addEventListener('click', () => fileInput.click());
        uploadArea.addEventListener('dragover', handleDragOver);
        uploadArea.addEventListener('dragleave', handleDragLeave);
        uploadArea.addEventListener('drop', handleDrop);
    }

    if (fileInput) {
        fileInput.addEventListener('change', handleFileSelect);
    }

    if (evaluateBtn) {
        evaluateBtn.addEventListener('click', evaluateExam);
    }

    if (createAnswerKeyBtn) {
        createAnswerKeyBtn.addEventListener('click', createAnswerKey);
    }

    if (downloadJsonBtn) downloadJsonBtn.addEventListener('click', downloadJsonReport);
    if (downloadCsvBtn) downloadCsvBtn.addEventListener('click', downloadCsvReport);
}

function initializeTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.getAttribute('data-tab');

            // Toggle buttons
            tabBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            // Toggle panes
            const panes = document.querySelectorAll('.tab-pane');
            panes.forEach(pane => {
                pane.classList.remove('active');
                if (pane.id === tabId || (tabId === 'question-view' && pane.id === 'questionResults') || (tabId === 'text-view' && pane.id === 'extractedText')) {
                    pane.classList.add('active');
                }
            });
        });
    });
}

function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    this.classList.add('active');
}

function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    this.classList.remove('active');
}

function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    this.classList.remove('active');
    const files = e.dataTransfer.files;
    handleFiles(files);
}

function handleFileSelect(e) {
    const files = e.target.files;
    handleFiles(files);
}

function handleFiles(files) {
    for (let file of files) {
        if (validateFile(file)) {
            uploadedFiles.push(file);
        }
    }
    updateFileList();
}

function validateFile(file) {
    const validTypes = ['image/jpeg', 'image/png', 'application/pdf'];
    const maxSize = 16 * 1024 * 1024; // 16MB

    if (!validTypes.includes(file.type)) {
        alert(`File ${file.name} is not supported. Please upload JPG, PNG, or PDF files.`);
        return false;
    }

    if (file.size > maxSize) {
        alert(`File ${file.name} is too large. Maximum size is 16MB.`);
        return false;
    }

    return true;
}

function updateFileList() {
    const fileList = document.getElementById('fileList');
    if (!fileList) return;

    fileList.innerHTML = uploadedFiles.length > 0 ? '<h3>Selected Documents:</h3>' : '';

    uploadedFiles.forEach((file, index) => {
        const fileItem = document.createElement('div');
        fileItem.className = 'file-item';
        fileItem.style.animation = `fadeIn 0.3s ease forwards ${index * 0.1}s`;
        fileItem.innerHTML = `
            <span>${file.name} <small>(${(file.size / 1024).toFixed(1)} KB)</small></span>
            <button onclick="removeFile(${index})" class="btn-small">✕</button>
        `;
        fileList.appendChild(fileItem);
    });
}

function removeFile(index) {
    uploadedFiles.splice(index, 1);
    updateFileList();
}

async function evaluateExam() {
    if (uploadedFiles.length === 0) {
        alert('Please upload exam sheets first.');
        return;
    }

    const answerKeyText = document.getElementById('answerKey').value;
    if (!answerKeyText) {
        alert('Please provide the answer key for comparison.');
        return;
    }

    showLoading();

    try {
        // Step 1: Upload Documents
        const formData = new FormData();
        uploadedFiles.forEach(file => {
            formData.append('files', file);
        });

        const uploadResponse = await fetch('/api/upload-exam', {
            method: 'POST',
            body: formData
        });

        if (!uploadResponse.ok) throw new Error('Document synchronization failed');
        const uploadData = await uploadResponse.json();

        // Step 2: Configure Answer Key
        const answerKeyPath = 'data/answer_keys/answer_key.json';
        const keyResponse = await fetch('/api/create-answer-key', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                answers: parseAnswerKey(answerKeyText),
                max_scores: parseMaxScores(),
                output_path: answerKeyPath
            })
        });

        if (!keyResponse.ok) throw new Error('Evaluation logic initialization failed');

        // Step 3: Run AI Evaluation
        const evaluateResponse = await fetch('/api/evaluate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image_paths: uploadData.files,
                answer_key_path: answerKeyPath,
                student_info: {
                    name: document.getElementById('studentName').value,
                    id: document.getElementById('studentId').value,
                    exam: document.getElementById('examName').value
                }
            })
        });

        if (!evaluateResponse.ok) throw new Error('Neural processing failed');

        const results = await evaluateResponse.json();
        evaluationResults = results;
        displayResults(results);

    } catch (error) {
        console.error('Critical System Error:', error);
        alert(`Error: ${error.message}. Please verify the server status.`);
    } finally {
        hideLoading();
    }
}

function parseAnswerKey(text) {
    const lines = text.split('\n').filter(line => line.trim());
    const answers = {};
    lines.forEach((line, index) => {
        answers[`q${index + 1}`] = line.trim();
    });
    return answers;
}

function parseMaxScores() {
    const maxScores = {};
    const inputs = document.querySelectorAll('.score-input');
    inputs.forEach((input, index) => {
        maxScores[`q${index + 1}`] = parseInt(input.value) || 10;
    });
    return maxScores;
}

function displayResults(results) {
    const resultsDiv = document.getElementById('results');
    const scoreVal = document.getElementById('val-score');
    const percentVal = document.getElementById('val-percent');
    const gradeVal = document.getElementById('val-grade');
    const questionResultsDiv = document.getElementById('questionResults');
    const extractedTextDiv = document.getElementById('extractedText');

    // Summary Update
    const summary = results.report.summary;
    scoreVal.textContent = `${summary.total_score} / ${summary.total_max}`;
    percentVal.textContent = `${summary.percentage}%`;
    gradeVal.textContent = summary.grade;

    // Question Breakdown
    let questionHtml = '';
    for (const [qid, result] of Object.entries(results.report.question_wise_results)) {
        questionHtml += `
            <div class="question-result">
                <div class="question-header">
                    <h4>Analysis of Question ${qid.replace('q', '')}</h4>
                    <span class="score-tag">${result.score} / ${result.max_score}</span>
                </div>
                <div class="feedback-text">${result.feedback}</div>
                <div class="tag-cloud">
                    ${result.matched_keywords.map(k => `<span class="tag">✓ ${k}</span>`).join('')}
                    ${result.missing_keywords.map(k => `<span class="tag" style="background: rgba(244,63,94,0.1); color: var(--accent); border-color: rgba(244,63,94,0.2)">✗ ${k}</span>`).join('')}
                </div>
                <div style="margin-top: 12px; font-size: 0.8rem; color: var(--text-secondary)">
                    Confidence: ${result.similarity}% | Coverage: ${result.keyword_coverage}%
                </div>
            </div>
        `;
    }
    questionResultsDiv.innerHTML = questionHtml;

    // OCR Extraction View
    let extractedHtml = '<div class="ocr-dump">';
    for (const [qid, text] of Object.entries(results.extracted_text)) {
        extractedHtml += `
            <div style="margin-bottom: 20px">
                <h5 style="color: var(--primary); margin-bottom: 8px">Segment ${qid}:</h5>
                <p style="background: rgba(0,0,0,0.3); padding: 12px; border-radius: 8px; font-family: monospace">${text || '[Unreadable/No Data]'}</p>
            </div>
        `;
    }
    extractedHtml += '</div>';
    extractedTextDiv.innerHTML = extractedHtml;

    resultsDiv.style.display = 'block';
    resultsDiv.scrollIntoView({ behavior: 'smooth' });
}

function createAnswerKey() {
    const text = document.getElementById('answerKey').value;
    const lines = text.split('\n').filter(line => line.trim());
    const container = document.getElementById('scoreInputs');

    container.innerHTML = '<h4 style="margin: 20px 0 12px">Define Score Weightage:</h4>';
    lines.forEach((_, index) => {
        const row = document.createElement('div');
        row.className = 'input-group';
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.gap = '12px';
        row.innerHTML = `
            <label style="margin:0; min-width: 100px">Question ${index + 1}</label>
            <input type="number" class="score-input" value="10" min="1" max="100">
        `;
        container.appendChild(row);
    });
}

function showLoading() {
    const loading = document.getElementById('loading');
    const btn = document.getElementById('evaluateBtn');
    if (loading) loading.style.display = 'block';
    if (btn) btn.disabled = true;
}

function hideLoading() {
    const loading = document.getElementById('loading');
    const btn = document.getElementById('evaluateBtn');
    if (loading) loading.style.display = 'none';
    if (btn) btn.disabled = false;
}

function downloadJsonReport() {
    if (!evaluationResults) return;
    const blob = new Blob([JSON.stringify(evaluationResults, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `evaluation_${Date.now()}.json`;
    a.click();
}

function downloadCsvReport() {
    if (!evaluationResults) return;
    let csv = 'Question,Score,Max,Similarity,Feedback\n';
    for (const [qid, res] of Object.entries(evaluationResults.report.question_wise_results)) {
        csv += `${qid},${res.score},${res.max_score},${res.similarity},"${res.feedback.replace(/"/g, '""')}"\n`;
    }
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `evaluation_${Date.now()}.csv`;
    a.click();
}
