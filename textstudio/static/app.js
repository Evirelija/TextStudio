"use strict";

const byId = (id) => document.getElementById(id);

// Наполнение значения вызывает обычное событие input, поэтому счётчики
// обновляются одинаково и при ручном вводе, и при выборе профиля.
function setInput(id, value) {
    const input = byId(id);
    if (!input || value === undefined) return;
    const text = String(value);
    if (input instanceof HTMLSelectElement && !Array.from(input.options).some((item) => item.value === text)) return;
    input.value = text;
    input.dispatchEvent(new Event("input", { bubbles: true }));
}

function updateIndicator(input) {
    if (input.dataset.lengthCounter) {
        const target = byId(input.dataset.lengthCounter);
        if (target) target.textContent = input.value.length + "/" + input.maxLength;
    }
    if (input.dataset.rangeOutput) {
        const target = byId(input.dataset.rangeOutput);
        if (target) target.textContent = input.value;
    }
}

for (const input of document.querySelectorAll("[data-length-counter], [data-range-output]")) {
    updateIndicator(input);
    input.addEventListener("input", () => updateIndicator(input));
}

function setPasswordVisibility(input, button, visible) {
    const start = input.selectionStart;
    const end = input.selectionEnd;
    const direction = input.selectionDirection;
    input.type = visible ? "text" : "password";
    if (start !== null && end !== null) input.setSelectionRange(start, end, direction);

    const action = visible ? "Скрыть пароль" : "Показать пароль";
    button.setAttribute("aria-label", action);
    button.title = action;
    button.querySelector("[data-password-icon-hidden]").hidden = visible;
    button.querySelector("[data-password-icon-visible]").hidden = !visible;
}

// Меняем только представление поля в браузере. Его значение и имя сохраняются.
for (const button of document.querySelectorAll("[data-password-toggle]")) {
    const input = byId(button.getAttribute("aria-controls"));
    if (!(input instanceof HTMLInputElement)) continue;

    button.addEventListener("click", () => setPasswordVisibility(input, button, input.type === "password"));
    window.addEventListener("pageshow", (event) => {
        if (event.persisted && input.type === "text") setPasswordVisibility(input, button, false);
    });
    button.hidden = false;
}

const menuButton = document.querySelector(".mobile-menu");
const shell = byId("app-shell");

function setMenu(open, restoreFocus = false) {
    if (!shell || !menuButton) return;
    shell.classList.toggle("menu-open", open);
    menuButton.setAttribute("aria-expanded", String(open));
    menuButton.setAttribute("aria-label", open ? "Закрыть меню" : "Показать меню");
    if (open) document.querySelector("#site-navigation .nav-item")?.focus();
    if (!open && restoreFocus) menuButton.focus();
}

for (const control of document.querySelectorAll("[data-menu-toggle]")) {
    control.addEventListener("click", () => setMenu(!shell?.classList.contains("menu-open"), true));
}

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && shell?.classList.contains("menu-open")) setMenu(false, true);
});

// Нативный dialog возвращает фокус на кнопку открытия и удерживает
// клавиатурную навигацию внутри окна. Указатель на фон обрабатывается отдельно.
for (const button of document.querySelectorAll("[data-dialog-open]")) {
    button.addEventListener("click", () => {
        const dialog = byId(button.dataset.dialogOpen);
        if (dialog instanceof HTMLDialogElement && !dialog.open) dialog.showModal();
    });
}

for (const button of document.querySelectorAll("[data-dialog-close]")) {
    button.addEventListener("click", () => button.closest("dialog")?.close());
}

for (const dialog of document.querySelectorAll("dialog")) {
    dialog.addEventListener("click", (event) => {
        if (event.target !== dialog) return;
        const rect = dialog.getBoundingClientRect();
        const outside = event.clientX < rect.left || event.clientX > rect.right ||
            event.clientY < rect.top || event.clientY > rect.bottom;
        if (outside) dialog.close();
    });
}

for (const button of document.querySelectorAll("[data-prompt]")) {
    button.addEventListener("click", () => {
        setInput("generator-prompt", button.dataset.prompt);
        setInput("generator-genre", button.dataset.genre);
        byId("generator-prompt")?.focus();
    });
}

const documentKind = byId("generator-document-kind");
const documentFields = byId("generator-document-fields");
const generatorPrompt = byId("generator-prompt");

if (documentKind && documentFields && generatorPrompt) {
    const serviceFields = documentFields.querySelectorAll("[data-service-document-field]");
    const promptRequired = byId("generator-prompt-required");
    const promptExamples = byId("generator-prompt-examples");

    function updateDocumentFields() {
        const kind = documentKind.value;
        const structured = kind !== "auto" && kind !== "free";
        documentFields.hidden = !structured;
        documentFields.open = structured;
        generatorPrompt.required = !structured;
        promptRequired.hidden = structured;
        promptExamples.hidden = structured;
        for (const field of serviceFields) {
            const applies = field.dataset.serviceDocumentField.split(" ").includes(kind);
            field.hidden = !applies;
            field.querySelector("input").disabled = !applies;
        }
    }

    documentKind.addEventListener("change", updateDocumentFields);
    window.addEventListener("pageshow", updateDocumentFields);
    updateDocumentFields();
}

byId("generator-template")?.addEventListener("change", (event) => {
    const option = event.currentTarget.selectedOptions[0];
    if (!option?.value) return;
    setInput("generator-prompt", option.dataset.templatePrompt);
    setInput("generator-genre", option.dataset.templateGenre);
});

byId("generator-profile")?.addEventListener("change", (event) => {
    const option = event.currentTarget.selectedOptions[0];
    if (!option?.value) return;
    const settings = option.dataset;
    setInput("generator-genre", settings.genre);
    setInput("generator-length", settings.length);
    setInput("generator-temperature", settings.temperature);
    setInput("generator-order", settings.order || undefined);
    setInput("generator-top-k", settings.topK || undefined);
    setInput("generator-seed", settings.seed);
});

for (const button of document.querySelectorAll("[data-demo-username]")) {
    button.addEventListener("click", () => {
        setInput("login-username", button.dataset.demoUsername);
        setInput("login-password", button.dataset.demoPassword);
        byId("login-password")?.focus();
    });
}

async function copyText(button) {
    const input = byId(button.dataset.copyTarget);
    const status = byId(button.dataset.copyStatus);
    if (!input || !status) return;
    try {
        await navigator.clipboard.writeText(input.value);
        status.textContent = "Текст скопирован";
    } catch {
        input.focus();
        input.select();
        status.textContent = "Текст выделен. Нажмите Ctrl+C, чтобы скопировать его.";
    }
}

for (const button of document.querySelectorAll("[data-copy-target]")) {
    button.addEventListener("click", () => copyText(button));
}

// Отсекаем слишком большие файлы до запроса. Сервер повторно проверяет размер.
for (const input of document.querySelectorAll("[data-max-file-bytes]")) {
    input.addEventListener("change", () => {
        const limit = Number(input.dataset.maxFileBytes);
        const oversized = Array.from(input.files).some((file) => file.size > limit);
        input.setCustomValidity(oversized ? "Выберите файл размером до " + limit / 1024 + " КиБ." : "");
        if (oversized) input.reportValidity();
    });
}

for (const form of document.querySelectorAll("[data-confirm], [data-busy]")) {
    form.addEventListener("submit", (event) => {
        if (form.dataset.confirm && !window.confirm(form.dataset.confirm)) {
            event.preventDefault();
            return;
        }
        const submit = event.submitter;
        if (!form.hasAttribute("data-busy") || !submit?.dataset.busyLabel) return;
        submit.dataset.originalLabel = submit.textContent.trim();
        submit.textContent = submit.dataset.busyLabel;
        submit.disabled = true;
        form.setAttribute("aria-busy", "true");
    });
}

// При возврате из кеша страницы форма снова готова к отправке.
window.addEventListener("pageshow", () => {
    for (const submit of document.querySelectorAll("[data-original-label]")) {
        submit.textContent = submit.dataset.originalLabel;
        submit.disabled = false;
        submit.form?.removeAttribute("aria-busy");
        delete submit.dataset.originalLabel;
    }
});
