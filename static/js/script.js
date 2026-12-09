// Upload page behaviour: file picking, drag & drop, preview, validation, loading state.
(function () {
  "use strict";

  var form = document.getElementById("upload-form");
  if (!form) { return; } // result page has no upload form

  var input = document.getElementById("id_image");
  var dropzone = document.getElementById("dropzone");
  var emptyBox = document.getElementById("dropzone-empty");
  var previewBox = document.getElementById("preview-wrapper");
  var previewImg = document.getElementById("preview-image");
  var fileName = document.getElementById("file-name");
  var errorBox = document.getElementById("client-error");
  var submitBtn = document.getElementById("submit-btn");
  var submitText = document.getElementById("submit-text");
  var spinner = document.getElementById("submit-spinner");
  var icon = document.getElementById("submit-icon");
  var resetBtn = document.getElementById("reset-btn");

  var maxMb = parseFloat(form.dataset.maxMb || "5");
  var allowedTypes = ["image/jpeg", "image/png"];
  var allowedExt = /\.(jpe?g|png)$/i;

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("d-none");
  }

  function clearAll() {
    input.value = "";
    previewImg.removeAttribute("src");
    previewBox.classList.add("d-none");
    emptyBox.classList.remove("d-none");
    errorBox.classList.add("d-none");
    submitBtn.disabled = true;
    resetBtn.classList.add("d-none");
  }

  function handleFile(file) {
    errorBox.classList.add("d-none");
    if (!file) { clearAll(); return; }

    var typeOk = allowedTypes.indexOf(file.type) !== -1 || allowedExt.test(file.name);
    if (!typeOk) {
      clearAll();
      showError("Unsupported file type. Please choose a JPG, JPEG or PNG image.");
      return;
    }
    if (file.size > maxMb * 1024 * 1024) {
      clearAll();
      showError("The image is too large. Maximum size is " + maxMb + " MB.");
      return;
    }

    var reader = new FileReader();
    reader.onload = function (e) {
      previewImg.src = e.target.result;
      fileName.textContent = file.name + " (" + (file.size / 1024).toFixed(0) + " KB)";
      emptyBox.classList.add("d-none");
      previewBox.classList.remove("d-none");
      submitBtn.disabled = false;
      resetBtn.classList.remove("d-none");
    };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener("click", function () { input.click(); });
  dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  input.addEventListener("change", function () { handleFile(input.files[0]); });

  ["dragenter", "dragover"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      handleFile(input.files[0]);
    }
  });

  resetBtn.addEventListener("click", clearAll);

  form.addEventListener("submit", function (e) {
    if (!input.files.length) {
      e.preventDefault();
      showError("Please choose an image first.");
      return;
    }
    submitBtn.disabled = true;
    spinner.classList.remove("d-none");
    icon.classList.add("d-none");
    submitText.textContent = "Analysing…";
  });
})();
