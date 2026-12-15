(() => {
  "use strict";

  const figure = document.querySelector(".protocol-diagram");
  const steps = document.getElementById("protocol-steps");
  const note = document.getElementById("write-note");
  const play = document.getElementById("write-play");
  const choices = figure.querySelectorAll("[data-outcome]");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const common = [
    ["Reserve", "The receiver reserves a slot and sends its descriptor to the source.", "back", 0],
    ["Grant", "The receiver authorizes a byte range and a transmission window.", "back", 0],
    ["Write", "The source sends segments to their offsets in the slot. Further grants can extend the write.", "send", 2]
  ];
  const paths = {
    commit: [...common,
      ["Commit", "The receiver verifies the complete input and signals the executor once the GPU can see it.", "forward", 4],
      ["Prefill", "The GPU processes the input and retains the model state. The raw slot is free for reuse.", "compute", 0]],
    revoke: [...common,
      ["Cancel", "The receiver stops issuing grants and invalidates the slot descriptor.", "back", 2],
      ["Drain", "Outstanding copies finish and the slot stays reserved through the grace period.", "drain", 1],
      ["Release", "The receiver can now assign this slot to a new write.", "free", 0]]
  };
  let path, index, timer, started = false;

  function show(i) {
    index = i;
    const [, description, direction, filled] = path[i];
    figure.dataset.phase = direction;
    note.textContent = description;
    [...steps.children].forEach((button, j) => button.setAttribute("aria-pressed", String(i === j)));
    figure.querySelectorAll(".slot-byte i").forEach((block, j) => block.classList.toggle("filled", j < filled));
  }

  function pause() {
    clearInterval(timer);
    timer = null;
    figure.classList.remove("running");
    play.classList.remove("is-playing");
    play.querySelector("span").textContent = index === path.length - 1 ? "Replay" : "Play";
  }

  function run() {
    started = true;
    if (index === path.length - 1) show(0);
    figure.classList.add("running");
    play.classList.add("is-playing");
    play.querySelector("span").textContent = "Pause";
    timer = setInterval(() => {
      if (index === path.length - 1) pause();
      else show(index + 1);
    }, 2200);
  }

  function select(outcome) {
    path = paths[outcome];
    for (const choice of choices) choice.setAttribute("aria-pressed", String(choice.dataset.outcome === outcome));
    steps.replaceChildren();
    path.forEach(([title], i) => {
      const step = document.createElement("button");
      step.type = "button";
      step.textContent = title;
      step.addEventListener("click", () => { started = true; show(i); pause(); });
      steps.append(step);
    });
    show(0);
    pause();
  }
  choices.forEach(button => button.addEventListener("click", () => {
    select(button.dataset.outcome);
    started = true;
    if (!reduced.matches) run();
    else show(3);
  }));
  play.addEventListener("click", () => timer ? pause() : run());
  select("commit");
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pause();
    else if (entry.intersectionRatio >= .7 && !started && !reduced.matches) run();
  }, {threshold: [0, .7]}).observe(figure);
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  reduced.addEventListener("change", pause);
})();
