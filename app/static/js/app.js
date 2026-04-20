'use strict';

document.addEventListener('DOMContentLoaded', () => {

  // ── Upload page ──────────────────────────────────────────────────────────
  const fileInput   = document.getElementById('fileInput');
  const dropZone    = document.getElementById('dropZone');
  const previewWrap = document.getElementById('previewWrap');
  const previewImg  = document.getElementById('previewImg');
  const fileNameEl  = document.getElementById('fileName');
  const uploadForm  = document.getElementById('uploadForm');
  const submitBtn   = document.getElementById('submitBtn');
  const spinner     = document.getElementById('spinner');

  function showPreview(file) {
    if (!file || !file.type.startsWith('image/')) return;
    if (file.size > 10 * 1024 * 1024) {
      alert('File size must be under 10 MB.');
      return;
    }
    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src = e.target.result;
      fileNameEl.textContent = file.name;
      previewWrap.classList.remove('d-none');
    };
    reader.readAsDataURL(file);
  }

  if (fileInput) {
    fileInput.addEventListener('change', () => showPreview(fileInput.files[0]));
  }

  if (dropZone) {
    dropZone.addEventListener('dragover', e => {
      e.preventDefault();
      dropZone.classList.add('drag-over');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', e => {
      e.preventDefault();
      dropZone.classList.remove('drag-over');
      const file = e.dataTransfer.files[0];
      if (file) {
        // Assign to input so the form picks it up
        const dt = new DataTransfer();
        dt.items.add(file);
        fileInput.files = dt.files;
        showPreview(file);
      }
    });
    // Click anywhere on drop zone opens file picker
    dropZone.addEventListener('click', e => {
      if (e.target.tagName !== 'BUTTON') fileInput.click();
    });
  }

  if (uploadForm) {
    uploadForm.addEventListener('submit', () => {
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analysing…';
      }
      if (spinner) spinner.classList.remove('d-none');
    });
  }

  // ── Auto-dismiss flash alerts ────────────────────────────────────────────
  document.querySelectorAll('.alert-dismissible').forEach(el => {
    setTimeout(() => el.querySelector('.btn-close')?.click(), 5000);
  });
});
