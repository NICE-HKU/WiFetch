(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const inputs = ["dependency", "link", "deadline", "sim-memory"].map($);
  const guide = [...document.querySelectorAll("[data-chapter]")];
  const play = $("sim-play");
  const scrub = $("sim-scrub");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const length = Number(scrub.max);
  const tasks = ["A", "B", "C"];
  const views = ["A₁", "A₂", "B", "C"];
  const owner = [0, 0, 1, 2];
  const sources = [0, 1, 2, 0];
  const positions = [61, 123, 185];
  const percent = t => t / length * 100 + "%";
  const stamp = time => Math.round(time) + " ms";
  const within = (event, t) => event.start <= t && t < event.end;
  let trace, reservations, commits, stops, events, chapters, blocks;
  let time = 0;
  let frame = 0;
  let started = false;
  let currentChapter = -1;

  function svg(parent, tag, attrs, label) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (label) node.textContent = label;
    parent.append(node);
    return node;
  }

  // The four inputs share three radios. A₁ and C originate at the same source.
  const radios = positions.map((y, i) => {
    const group = svg($("radio-nodes"), "g", {transform: `translate(9 ${y})`});
    svg(group, "use", {href: "#radio-icon", x: 21});
    svg(group, "text", {x: 46, y: 6}, "S" + (i + 1));
    svg(group, "text", {x: 82, y: 6, class: "source-views"}, ["A₁ · C", "A₂", "B"][i]);
    return group;
  });
  const slots = views.map((label, i) => {
    const y = 57 + 43 * i;
    const sy = positions[sources[i]];
    const radio = svg($("routes"), "path", {d: `M142 ${sy} C180 ${sy} 180 ${y} 219 ${y}`});
    const chip = svg($("routes"), "path", {d: `M399 ${y} C450 ${y} 447 112 491 112`});
    const group = svg($("slots"), "g", {transform: `translate(219 ${y})`});
    svg(group, "rect", {x: 0, y: -17, rx: 5, width: 180, height: 35});
    svg(group, "text", {x: 12, y: 6, class: "input-id"}, label);
    const state = svg(group, "text", {x: 168, y: 6, "text-anchor": "end"});
    return {group, state, radio, chip};
  });
  const payload = svg($("routes"), "circle", {r: 4.3, fill: "#97f5fc"});
  const answerLabels = tasks.map((task, i) =>
    svg($("answers"), "text", {x: (i - 1) * 56, y: 4, "text-anchor": "middle"}, task));

  function buildTrack(id, intervals) {
    const line = $(id);
    line.replaceChildren();
    return intervals.map(event => {
      const seg = document.createElement("span");
      const name = event.kind === "answer" ? tasks[event.task] : views[event.view];
      const type = event.kind || "upload";
      seg.className = "bar " + type;
      seg.style.left = percent(event.start);
      seg.style.width = percent(event.end - event.start);
      seg.title = `${name} · ${type === "stage" ? "prefill" : type} · ${stamp(event.start)} – ${stamp(event.end)}`;
      if (event.end - event.start >= 95) seg.textContent = name;
      line.append(seg);
      return {seg, event};
    });
  }

  function slotState(i, t, transfer, job) {
    const task = trace.tasks[owner[i]];
    if (t < task.arrival) return "Pending";
    if (stops[i] <= t) return "Revoked";
    if (transfer?.view === i) return "Writing";
    if (job?.view === i) return "Prefill";
    if (t >= task.finish) return task.used.includes(i) ? "Released" : "Unused";
    if (commits[i] <= t) {
      const processed = trace.gpu.some(g => g.view === i && g.end <= t);
      if (processed) return "Processed";
      return "Committed";
    }
    if (reservations[i] <= t) return "Reserved";
    if (task.stop <= t) return "Skipped";
    if (task.waiting !== null && task.waiting <= t) return "No space";
    return "Waiting";
  }

  function drawBoard(t) {
    const transfer = trace.uplink.find(event => within(event, t));
    const job = trace.gpu.find(event => within(event, t));
    radios.forEach((node, i) => node.classList.toggle("sending", sources[transfer?.view] === i));
    slots.forEach((slot, i) => {
      const status = slotState(i, t, transfer, job);
      slot.group.setAttribute("class", status.toLowerCase().replace(" ", "-"));
      slot.state.textContent = status;
      slot.radio.classList.toggle("on-air", transfer?.view === i);
      slot.chip.classList.toggle("prefilling", job?.view === i);
    });
    payload.style.display = transfer ? "" : "none";
    if (transfer) {
      const path = slots[transfer.view].radio;
      const fraction = (t - transfer.start) / (transfer.end - transfer.start);
      const point = path.getPointAtLength(path.getTotalLength() * fraction);
      payload.setAttribute("cx", point.x);
      payload.setAttribute("cy", point.y);
    }
    $("processor").setAttribute("class", job?.kind || "idle");
    $("gpu-mode").textContent = !job ? "GPU" : job.kind === "answer" ? "Answer" : "Prefill";
    $("gpu-task").textContent = !job ? "Idle" : job.kind === "answer" ? tasks[job.task] : views[job.view];
    answerLabels.forEach((label, i) => {
      const request = trace.tasks[i];
      const returned = request.timely && request.finish <= t;
      const missed = request.deadline <= t && !request.timely;
      label.textContent = tasks[i] + (missed ? " ×" : returned ? " ✓" : " ·");
      label.setAttribute("class", missed ? "missed" : returned ? "returned" : "");
    });
    const [, used, reserved] = trace.memory.findLast(sample => sample[0] <= t);
    const capacity = Number($("sim-memory").value);
    $("mem-used").style.width = 100 * used / capacity + "%";
    $("mem-held").style.width = 100 * reserved / capacity + "%";
    $("mem-text").textContent = `${Math.round(used)} MB used · ${Math.round(reserved)} MB incl. reservations`;
  }

  function explain(t) {
    const [a, b, c] = trace.tasks;
    const pair = $("dependency").value === "pair";
    if (t < commits[0]) {
      if (c.waiting !== null && t >= c.waiting && t < reservations[3]) {
        return ["C waits for memory", "The receiver has already promised space to A and B, including their future GPU state."];
      }
      if (within(trace.uplink.find(e => e.view === 2), t)) {
        return ["B gets the next grant", "B needs its input sooner. A can resume its first write after B commits."];
      }
      return pair
        ? ["Reserve A₁ and A₂ together", "A needs both inputs. The receiver can reserve the pair before the first byte arrives."]
        : ["Start with A₁ alone", "A₁ is sufficient for an answer. The receiver will reconsider the extra value of A₂ after A₁ commits."];
    }
    if (t < a.stop) {
      if (t >= 200 && $("link").value === "drop" && commits[1] > t && reservations[1] <= t) {
        return ["Source 2 slows down", "Its rate falls from 10.22 to 4.39 Mbit/s. The receiver reassesses whether A₂ can arrive in time."];
      }
      if (a.waiting !== null && a.waiting <= t && t < reservations[1]) {
        return ["A₂ waits for space", "B and C have priority on the available memory. A can already answer from its first input."];
      }
      if (reservations[1] <= t) {
        const deadline = trace.bundles.find(g => g.views.includes(1)).due.at(-1);
        return ["Leave time for inference", `A₂ is due by ${stamp(deadline)}. The GPU needs the remaining ${stamp(a.deadline - deadline)} to process it and answer.`];
      }
      return ["A₁ is ready for inference", "The GPU can start processing A₁. The receiver now considers whether to fetch A₂."];
    }
    if (t >= Math.max(...trace.tasks.map(task => task.timely ? task.finish : task.deadline))) {
      if (!b.timely) return ["B misses its deadline", "Its input arrived, but there was too little time left on the shared GPU to produce an answer."];
      if (pair && !a.used.includes(1)) return ["A returns with a missing input", "All three responses arrive in time. A lacks the required pair, so its response earns no utility."];
      return ["All three answers arrive on time", `A uses ${a.used.length === 2 ? "both inputs" : "A₁ alone"}. Change one condition to see how WiFetch reallocates the link.`];
    }
    if (stops[1] <= t) {
      return ["Revoke the unfinished write", "A₂ is unlikely to commit in time. The receiver stops its grants and gives B the uplink."];
    }
    if (!a.used.includes(1)) {
      const why = a.reason === "p2_index" ? "The expected gain from A₂ no longer covers its cost." : "The remaining time rules out another useful input.";
      return ["Answer from A₁", why + " The GPU can finish A using its first input."];
    }
    if (c.waiting !== null && t >= reservations[3]) {
      return ["Memory becomes available to C", "The receiver now has room for both C’s input and the model state the GPU will keep after prefill."];
    }
    return ["Both inputs have committed", "The receiver stops fetching for A. The GPU finishes the remaining work and generates the answer."];
  }

  function render(t) {
    time = Math.min(length, Math.max(0, t));
    scrub.value = Math.round(time);
    scrub.setAttribute("aria-valuetext", stamp(time));
    $("sim-clock").textContent = stamp(time);
    $("sim-cursor").style.left = percent(time);
    for (const {event, seg} of blocks) {
      seg.classList.toggle("future", time < event.start);
      seg.classList.toggle("current", within(event, time));
    }
    drawBoard(time);
    const [head, detail] = explain(time);
    if ($("decision-detail").textContent !== detail) {
      $("decision-head").textContent = head;
      $("decision-detail").textContent = detail;
    }
    const chapter = time < commits[0] ? 0 : time < trace.tasks[0].stop ? 1 : 2;
    if (currentChapter !== chapter) {
      currentChapter = chapter;
      guide.forEach((button, i) => button.setAttribute("aria-pressed", String(i === chapter)));
      $("chapter-summary").textContent = guide[chapter].querySelector("span").textContent;
    }
    $("sim-prev").disabled = time <= 0;
    $("sim-next").disabled = time >= length;
  }

  function pause() {
    cancelAnimationFrame(frame);
    frame = 0;
    play.classList.remove("is-playing");
    play.querySelector("span").textContent = time >= length ? "Replay" : "Play";
  }

  function seek(t) {
    started = true;
    render(t);
    pause();
  }

  function animate() {
    started = true;
    if (time >= length) render(0);
    play.classList.add("is-playing");
    play.querySelector("span").textContent = "Pause";
    // Map the three decisions to a reading pace that stays fixed across pause and resume.
    const marks = [...chapters, length];
    const clock = [0, 3200, 6400, 12200];
    function interpolate(value, from, to) {
      const i = from.findIndex(x => x > value);
      if (i === -1) return to.at(-1);
      const fraction = (value - from[i - 1]) / (from[i] - from[i - 1]);
      return to[i - 1] + fraction * (to[i] - to[i - 1]);
    }
    const start = performance.now() - interpolate(time, marks, clock);
    function tick(now) {
      render(interpolate(Math.max(0, now - start), clock, marks));
      if (time >= length) pause();
      else frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }

  function loadSchedule() {
    trace = window.wiFetchSchedules[inputs.map(input => input.value).join("-")];
    const a = trace.tasks[0];
    const allCommits = trace.tasks.flatMap(task => task.commits);
    commits = views.map((_, i) => allCommits.find(([, v]) => v === i)?.[0] ?? Infinity);
    reservations = views.map((_, i) => trace.bundles.find(group => group.views.includes(i))?.at ?? Infinity);
    stops = views.map((_, i) => trace.revoked.find(event => event.view === i)?.at ?? Infinity);
    const last = trace.bundles.filter(group => group.task === 0).at(-1);
    const due = last.due.at(-1);
    $("commit-limit").style.left = percent(due);
    $("answer-limit").style.left = percent(a.deadline);
    $("due-caption").textContent = `${views[last.views.at(-1)]} due by ${stamp(due)}`;
    $("answer-caption").textContent = "A deadline " + stamp(a.deadline);
    blocks = [...buildTrack("sim-uplink", trace.uplink), ...buildTrack("sim-gpu", trace.gpu)];
    chapters = [0, commits[0], a.stop];
    events = [...new Set([0, length, ...trace.bundles.map(group => group.at),
      ...trace.tasks.map(task => task.waiting).filter(t => t !== null),
      ...($("link").value === "drop" ? [200] : []),
      ...allCommits.map(([t]) => t), ...trace.tasks.flatMap(task => [task.stop, task.finish]),
      ...trace.gpu.flatMap(job => [job.start, job.end]), ...trace.revoked.map(event => event.at)])].sort((a, b) => a - b);
    render(time);
  }

  inputs.forEach(input => input.addEventListener("change", () => {
    const wasPlaying = frame !== 0;
    pause();
    loadSchedule();
    const a = trace.tasks[0];
    const focus = {
      dependency: 10, link: trace.revoked[0]?.at ?? Math.min(250, a.stop),
      deadline: a.deadline === 1800 ? 75 : a.stop, "sim-memory": 112
    };
    seek(focus[input.id]);
    if (wasPlaying && !reduced.matches) animate();
  }));
  guide.forEach((button, i) => button.addEventListener("click", () => seek(chapters[i])));
  play.addEventListener("click", () => frame ? pause() : animate());
  scrub.addEventListener("input", () => seek(scrub.valueAsNumber));
  $("sim-prev").addEventListener("click", () => seek(events.findLast(t => t < time) ?? 0));
  $("sim-next").addEventListener("click", () => seek(events.find(t => t > time) ?? length));
  $("sim-reset").addEventListener("click", () => seek(0));
  loadSchedule();
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pause();
    else if (entry.intersectionRatio >= .55 && !started && !reduced.matches) animate();
  }, {threshold: [0, .55]}).observe(document.querySelector(".scheduler-console"));
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  reduced.addEventListener("change", pause);
})();
