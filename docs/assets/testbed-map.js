(() => {
  "use strict";

  // Locations in the photograph and floor plan from Figure 16, in source order.
  const layouts = {
    photo: [
      {name: "AGX", point: [.0398, .4664], label: [.19, .61]},
      {name: "Nano 1", point: [.0357, .4148], label: [.17, .25]},
      {name: "Nano 2", point: [.8928, .4367], label: [.83, .28]},
      {name: "AP / GPU host", point: [.4564, .3969], label: [.47, .20]}
    ],
    plan: [
      {name: "AGX", point: [.5616, .8128], label: [.64, .86]},
      {name: "Nano 1", point: [.2623, .8164], label: [.22, .86]},
      {name: "Nano 2", point: [.8726, .2000], label: [.81, .14]},
      {name: "Wi-Fi AP", point: [.6209, .4073], label: [.76, .33]},
      {name: "GPU host", point: [.5390, .3890], label: [.41, .27]}
    ]
  };

  function svg(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  }
  function line(a, b, style) {
    return svg("line", {x1: a[0] * 1000, y1: a[1] * 750, x2: b[0] * 1000, y2: b[1] * 750, class: style});
  }

  window.createTestbedMap = function (root, redraw) {
    const scene = root.querySelector(".lab-scene");
    const image = scene.querySelector(".room-image");
    const overlay = scene.querySelector(".route-overlay");
    const labels = scene.querySelector(".node-labels");
    const choices = root.querySelectorAll("[data-layout]");
    const packet = svg("circle", {r: 6, class: "map-packet", visibility: "hidden"});
    let points, routes, nodes;

    function build(layout) {
      points = layouts[layout];
      scene.classList.toggle("floor-plan", layout === "plan");
      image.src = layout === "photo" ? "assets/lab-room.webp" : "assets/lab-plan.webp";
      image.alt = layout === "photo" ? "The Jetson devices and GPU host in CB806A" : "Floor plan of CB806A with the Jetsons, Wi-Fi access point and GPU host";
      routes = points.slice(0, 3).map(node => line(node.point, points[3].point, "route"));
      overlay.replaceChildren(...routes);
      if (layout === "plan") overlay.append(line(points[3].point, points[4].point, "route ethernet"));
      overlay.append(packet);
      labels.replaceChildren();
      nodes = points.map(node => {
        const pin = svg("circle", {cx: node.point[0] * 1000, cy: node.point[1] * 750, r: 7, class: "map-pin"});
        overlay.append(line(node.point, node.label, "leader"), pin);
        const label = document.createElement("span");
        label.className = "map-node-label";
        label.style.left = node.label[0] * 100 + "%";
        label.style.top = node.label[1] * 100 + "%";
        const reading = document.createElement("small");
        const grants = document.createElement("span"), received = document.createElement("span");
        const divider = document.createElement("span");
        divider.className = "reading-divider";
        divider.textContent = " · ";
        reading.hidden = true;
        reading.append(grants, divider, received);
        label.append(node.name, reading);
        labels.append(label);
        return {label, pin, reading, grants, received};
      });
      for (const button of choices) button.setAttribute("aria-pressed", String(button.dataset.layout === layout));
    }

    function draw(sources, gpuActive = false, transfer = null) {
      const uplinkActive = sources.some(s => s.active);
      nodes.forEach(({label, pin, reading, grants, received}, i) => {
        const source = sources[i];
        const hostActive = i === 3 ? uplinkActive || (points === layouts.photo && gpuActive) : gpuActive;
        const active = source ? source.active : hostActive;
        label.classList.toggle("active", active);
        pin.classList.toggle("active", active);
        if (source) {
          routes[i].classList.toggle("active", active);
          if (source.share !== undefined) routes[i].style.strokeWidth = active ? 2 + 4 * source.share : "";
          if (source.grants !== undefined) {
            reading.hidden = false;
            grants.textContent = source.grants + (source.grants === 1 ? " grant" : " grants");
            received.textContent = source.received;
          }
        }
      });
      packet.setAttribute("visibility", transfer ? "visible" : "hidden");
      if (transfer) {
        const a = points[transfer.source].point, b = points[3].point;
        packet.setAttribute("cx", (a[0] + (b[0] - a[0]) * transfer.fraction) * 1000);
        packet.setAttribute("cy", (a[1] + (b[1] - a[1]) * transfer.fraction) * 750);
      }
    }

    for (const button of choices) button.addEventListener("click", () => {
      if (button.getAttribute("aria-pressed") === "true") return;
      build(button.dataset.layout);
      redraw();
    });
    build("photo");
    return {draw};
  };
})();
