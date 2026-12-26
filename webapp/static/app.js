"use strict";
document.querySelector("#details").onclick = () => document.querySelector("#about").showModal();
document.querySelector("#print")?.addEventListener("click", () => window.print());
const form = document.querySelector("#assessment");
if (form) {
  const fields = Array.from(form.querySelectorAll("[required]"));
  function update() {
    const n = fields.filter(el => el.value && el.validity.valid).length;
    document.querySelector("#count").textContent = n + " / " + fields.length;
    document.querySelector("progress").value = n;
  }
  function clearErrors() {
    document.querySelectorAll("em, #alert").forEach(node => node.remove());
    fields.forEach(el => el.removeAttribute("aria-invalid"));
  }
  form.addEventListener("input", e => {
    e.target.removeAttribute("aria-invalid");
    e.target.closest("label")?.querySelector("em")?.remove();
    update();
  });
  form.addEventListener("reset", e => {
    e.preventDefault();
    form.querySelectorAll("select, input").forEach(el => el.value = "");
    clearErrors();
    update();
    window.scrollTo(0,0);
  });
  for (const button of document.querySelectorAll("[data-sample]")) {
    button.onclick = () => {
      form.reset();
      const sample = JSON.parse(button.dataset.sample);
      fields.forEach(el => el.value = sample[el.name]);
      form.elements.namedItem("name").value = button.textContent;
      update();
    };
  }
  update();
  document.querySelector("#alert")?.focus();
  window.addEventListener("pageshow", e => { if (e.persisted) form.reset(); });
}
