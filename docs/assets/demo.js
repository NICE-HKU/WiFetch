(() => {
  "use strict";

  const trace = window.wiFetchReplay;
  const methods = [
    {name: "WiFetch", color: "#0072b2", dash: "", border: "solid"},
    {name: "Bundle-SRPT", color: "#e69f00", dash: "6 4", border: "dashed"},
    {name: "Airtime-SRPT", color: "#009e73", dash: "6 2 1 2", border: "dashed"},
    {name: "Smith bundle-SRPT", color: "#d55e00", dash: "2 3", border: "dotted"},
    {name: "Value-aware SEDF-SAF", color: "#cc79a7", dash: "8 3 2 3", border: "dashed"}
  ];
  const end = trace.end;
  const clock = document.getElementById("cursor-time");
  const slider = document.getElementById("run-time");
  const playButton = document.getElementById("run-play");
  const speed = document.getElementById("run-speed");
  const picker = document.getElementById("policy-picker");
  const takeaway = document.getElementById("run-takeaway");
  const plots = [];
  const mapMethod = document.getElementById("map-method");
  const activityWindow = document.getElementById("activity-window");
  const answerCount = document.getElementById("run-answers");
  const kilobytes = new Intl.NumberFormat("en", {maximumFractionDigits: 1});
  const emptyWindow = {bytes: [0, 0, 0], grants: [0, 0, 0]};
  let memory = "256";
  let second = slider.valueAsNumber;
  let playing = false;
  let selectedMethod = 0;
  let frame = 0;
  let series;

  function timestamp(t) {
    return [Math.floor(t / 60), Math.floor(t % 60)].map(n => String(n).padStart(2, "0")).join(":");
  }
  function at(points, t) {
    return points.findLast(point => point[0] <= t)[1];
  }
  function runData(key) {
    return methods.map(({name}) => {
      const {activity, utility} = trace.budgets[key][name];
      const payload = [[0, 0]], answers = [0];
      let bytes = 0;
      for (const [i, window] of activity.entries()) {
        bytes += window.bytes.reduce((sum, value) => sum + value, 0);
        payload.push([i + 1, bytes / 1e6]);
        answers.push(answers[i] + window.correct);
      }
      return {activity, payload, answers, utility};
    });
  }
  function svgElement(tag, attrs, text) {
    const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key,value] of Object.entries(attrs)) item.setAttribute(key,value);
    if (text !== undefined) item.textContent = text;
    return item;
  }

  const cells = methods.map((method, index) => {
    const row = document.getElementById("run-scores").insertRow();
    const header = document.createElement("th");
    header.scope = "row";
    const name = document.createElement("button");
    name.type = "button";
    name.className = "policy-name";
    name.title = "Replay " + method.name + " on the testbed";
    name.setAttribute("aria-pressed", String(index === selectedMethod));
    row.classList.toggle("selected", index === selectedMethod);
    name.addEventListener("click", () => selectPolicy(index));
    const key = document.createElement("i");
    key.className = "policy-key";
    key.style.borderTopColor = method.color;
    key.style.borderTopStyle = method.border;
    name.append(key, document.createTextNode(method.name.replace("Smith bundle", "Smith-ordered bundle")));
    picker.add(new Option(name.textContent, String(index)));
    header.append(name);
    row.append(header);
    return {row, button: name, mb: row.insertCell(), wtu: row.insertCell()};
  });

  function selectPolicy(index) {
    selectedMethod = index;
    picker.selectedIndex = index;
    for (const [i, cell] of cells.entries()) {
      cell.button.setAttribute("aria-pressed", String(i === index));
      cell.row.classList.toggle("selected", i === index);
    }
    plots.forEach(plot => plot.draw());
    drawMap();
  }
  picker.addEventListener("change", () => selectPolicy(picker.selectedIndex));

  function makePlot(id, metric, showTime) {
    const svg = document.getElementById(id);
    const left = 35, right = 9, top = 10;
    let width, height, ticks, plotBottom, cursor, clip, markers;
    function x(t) { return left + t / end * (width - left - right); }
    function y(value) { return plotBottom - value / ticks.at(-1) * (plotBottom - top); }

    function draw() {
      const box = svg.getBoundingClientRect();
      if (!box.width) return;
      width = Math.round(box.width);
      height = Math.round(box.height);
      plotBottom = height - (showTime ? 25 : 7);
      ticks = metric === "utility" ? [0,.05,.10,.15,.20,.25] :
        (memory === "256" ? [0,10,20,30,40,50] : [0,25,50,75,100,125]);
      svg.setAttribute("viewBox","0 0 " + width + " " + height);
      svg.replaceChildren();
      const defs = svgElement("defs",{});
      const clipPath = svgElement("clipPath",{id: id + "-past"});
      clip = svgElement("rect",{x:left-1, y:0, height:height});
      clipPath.append(clip); defs.append(clipPath); svg.append(defs);
      for (const value of ticks) {
        const py = y(value);
        svg.append(svgElement("line",{x1:left,x2:width-right,y1:py,y2:py,stroke: value ? "#e1eaf0" : "#aebfca"}));
        const label = metric === "utility" ? value.toFixed(2) : String(value);
        svg.append(svgElement("text",{x:left-6,y:py+3.5,"text-anchor":"end"},label));
      }
      if (showTime) {
        const xs = width < 360 ? [0,50,100,end] : [0,30,60,90,120,end];
        for (const t of xs) {
          const pos = x(t);
          const anchor = t === 0 ? "start" : t === end ? "end" : "middle";
          svg.append(svgElement("text",{x:pos,y:height-5,"text-anchor":anchor}, t + " s"));
        }
      }
      const past = svgElement("g",{"clip-path": "url(#" + id + "-past)"});
      const order = methods.map((_, i) => i).filter(i => i !== selectedMethod);
      order.push(selectedMethod);
      for (const i of order) {
        const points = series[i][metric];
        let d = "M" + x(0) + " " + y(0);
        for (const [t,value] of points) d += "H" + x(t).toFixed(2) + "V" + y(value).toFixed(2);
        const line = {d,fill:"none",stroke:methods[i].color,"stroke-width":i === selectedMethod ? 2.7 : 1.8,
          "stroke-dasharray":methods[i].dash || "none","stroke-linejoin":"round"};
        const selected = i === selectedMethod;
        svg.append(svgElement("path",{...line,opacity:selected ? .72 : .46}));
        past.append(svgElement("path",{...line,opacity:selected ? 1 : .76}));
      }
      svg.append(past);
      cursor = svgElement("line",{y1:top-3,y2:plotBottom,stroke:"#5a7183","stroke-width":1,"stroke-dasharray":"2 3"});
      svg.append(cursor);
      markers = methods.map((method,i) => {
        const marker = svgElement("circle",{r:i===selectedMethod?4:2.8,fill:method.color,stroke:"#fff","stroke-width":1});
        marker.setAttribute("opacity",selectedMethod === i ? 1 : .84);
        return marker;
      });
      for (const i of order) svg.append(markers[i]);
      update(second);
    }
    function update(t) {
      if (!cursor) return;
      const px = x(t);
      cursor.setAttribute("x1",px); cursor.setAttribute("x2",px);
      clip.setAttribute("width",px-left+2);
      markers.forEach((marker,i) => {
        marker.setAttribute("cx",px);
        marker.setAttribute("cy",y(at(series[i][metric],t)));
      });
    }
    function scrub(event) {
      const px = event.clientX - svg.getBoundingClientRect().left;
      setTime((px-left)/(width-left-right)*end);
    }
    svg.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      pause();
      svg.setPointerCapture(event.pointerId);
      scrub(event);
    });
    svg.addEventListener("pointermove", event => {
      if (svg.hasPointerCapture(event.pointerId)) scrub(event);
    });
    new ResizeObserver(draw).observe(svg);
    return {draw, update};
  }
  const map = createTestbedMap(document.getElementById("run-visual"), drawMap);
  function drawMap() {
    const {activity, answers} = series[selectedMethod];
    const window = second ? activity[second - 1] : emptyWindow;
    const total = window.bytes.reduce((sum, bytes) => sum + bytes, 0);
    map.draw(window.bytes.map((bytes, i) => {
      const grants = window.grants[i];
      const size = bytes < 1000 ? bytes + " B" : kilobytes.format(bytes / 1000) + " kB";
      return {active: grants > 0 || bytes > 0, share: total ? bytes / total : 0, grants, received: size};
    }));
    mapMethod.textContent = picker.selectedOptions[0].text;
    activityWindow.textContent = second ? (second - 1) + "–" + second + " s" : "0 s";
    answerCount.textContent = answers[second];
    const devices = [["agx", "AGX"], ["nano1", "Nano 1"], ["nano2", "Nano 2"]];
    document.getElementById("phy-rates").textContent = devices.map(([key, name]) => {
      const sample = trace.phy[key].findLast(interval => interval[0] <= second);
      return name + "  " + sample[2].toFixed(1) + " Mbit/s";
    }).join("   ·   ");
  }

  function setTime(t) {
    second = Math.round(Math.max(0, Math.min(end, t)));
    slider.value = second;
    slider.setAttribute("aria-valuetext",second + " seconds of " + end);
    clock.textContent = timestamp(second);
    drawMap();
    for (const [i, reading] of cells.entries()) {
      reading.mb.textContent = at(series[i].payload,second).toFixed(1);
      reading.wtu.textContent = at(series[i].utility,second).toFixed(4);
    }
    for (const plot of plots) plot.update(second);
    playButton.querySelector("span").textContent = playing ? "Pause" : second === end ? "Replay" : "Play";
  }
  function setBudget(value) {
    memory = value;
    series = runData(memory);
    for (const button of document.querySelectorAll("[data-memory]")) {
      button.setAttribute("aria-pressed",String(button.dataset.memory === memory));
    }
    takeaway.textContent = memory === "256"
      ? "With 256 MB, the top two policies finish with nearly equal utility. Compare how much data each receives."
      : "With 8 GB, WiFetch receives the fewest bytes and earns the highest utility in this run.";
    for (const plot of plots) plot.draw();
    setTime(second);
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(frame);
    playButton.classList.remove("is-playing");
    setTime(second);
  }
  function play() {
    playing = true;
    if (second === end) setTime(0);
    const initial = second, start = performance.now(), rate = Number(speed.value);
    playButton.classList.add("is-playing");
    setTime(second);
    function advance(now) {
      const next = Math.min(end, initial + Math.floor((now-start)*rate/1000));
      if (second !== next) setTime(next);
      if (next < end) frame = requestAnimationFrame(advance);
      else pause();
    }
    frame = requestAnimationFrame(advance);
  }
  slider.max = end;
  slider.addEventListener("input",() => {
    const t = slider.valueAsNumber;
    pause();
    setTime(t);
  });
  playButton.addEventListener("click",() => playing ? pause() : play());
  speed.addEventListener("change", () => {
    if (playing) {
      pause();
      play();
    }
  });
  for (const button of document.querySelectorAll("[data-memory]")) {
    button.addEventListener("click",() => setBudget(button.dataset.memory));
  }
  plots.push(makePlot("payload-plot","payload",false), makePlot("utility-plot","utility",true));
  setBudget(memory);

  document.addEventListener("visibilitychange",() => { if (document.hidden) pause(); });
  new IntersectionObserver(([entry]) => { if (!entry.isIntersecting && playing) pause(); })
    .observe(document.getElementById("run-panel"));
})();
