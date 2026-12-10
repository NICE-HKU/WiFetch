(() => {
  "use strict";
  const concept = document.querySelector(".concept");
  const notes = {
    batch: "The GPU waits for both writes. All input processing and answer generation share the time remaining after the last commit.",
    progressive: "The GPU starts prefill at the first commit. The next write shares time with computation, leaving more time before the answer deadline."
  };
  const choices = concept.querySelectorAll("[data-mode-choice]");
  choices.forEach(choice => choice.addEventListener("click", () => {
    const mode = choice.dataset.modeChoice;
    concept.dataset.mode = mode;
    choices.forEach(button => button.setAttribute("aria-pressed", String(button === choice)));
    document.getElementById("timing-note").textContent = notes[mode];
  }));

  const figures = {
    e2e: ["Fig. 6 · Application WTU and deadline-constrained accuracy (DCA) across the four offered loads.",
          "Four panels show WTU and DCA against load under 256 MB and 8 GB."],
    live_sim: ["Fig. 14 · Measured utility on the controlled uplink and matched simulation across 40 configurations.",
               "Measured versus simulated WTU across configurations, with a detailed comparison at load 2.0 and 256 MB."],
    ota: ["Fig. 17 · Measured application WTU on shared Wi-Fi under both task-memory budgets.",
          "WTU for five schedulers on the three-device Wi-Fi testbed across four loads, at 256 MB and 8 GB."]
  };
  const buttons = document.querySelectorAll("[data-figure]");
  buttons.forEach(button => button.addEventListener("click", () => {
    const name = button.dataset.figure;
    const path = "figures/fig_" + name;
    const [caption, description] = figures[name];
    buttons.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    document.getElementById("figure-open").href = path + ".pdf";
    document.getElementById("figure-pdf").href = path + ".pdf";
    document.getElementById("figure-preview").src = path + ".webp";
    document.getElementById("figure-preview").alt = description;
    document.getElementById("figure-caption").textContent = caption;
  }));
})();
