(() => {
  "use strict";
  const methods = [["WiFetch","WiFetch"], ["Bundle-SRPT","Progressive bundle-SRPT"],
    ["Airtime-SRPT","Airtime-SRPT"], ["Smith bundle-SRPT","Smith-ordered bundle-SRPT"],
    ["Value-aware SEDF-SAF","Value-aware SEDF-SAF"]];
  const inputs = ["layer","memory","load"].map(id => document.getElementById(id));
  function render() {
    const [platform,memory,load] = inputs.map(input => input.value);
    const selected = window.wiFetchResults.curves.filter(row =>
      row.layer === platform && Number(row.memory_mb) === Number(memory) && Number(row.load) === Number(load));
    const tbody = document.getElementById("scores-body");
    tbody.replaceChildren();
    for (const [key, label] of methods) {
      const row = tbody.insertRow();
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = label;
      row.append(name);
      for (const metric of ["wtu","dca"]) {
        const data = selected.find(r => r.method === key && r.metric === metric);
        row.insertCell().textContent = metric === "wtu" ? data.mean.toFixed(3) : (100*data.mean).toFixed(1) + "%";
      }
    }
    document.getElementById("samples").textContent = "Means over " + selected[0].n +
      " paired seeds. DCA counts correct answers before the deadline. WTU weights each timely correct answer by task priority. Both use all arrivals as the denominator.";
  }
  inputs.forEach(input => input.addEventListener("change",render));
  render();
  for (const [number, columns, records] of window.wiFetchResults.tables) {
    const entry = document.getElementById("table-" + number);
    const wrap = document.createElement("div");
    wrap.className = "paper-table";
    const table = document.createElement("table");
    table.setAttribute("aria-label", entry.querySelector("summary").textContent.trim());
    const head = table.createTHead().insertRow();
    for (const column of columns) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = column;
      head.append(cell);
    }
    const body = table.createTBody();
    for (const values of records) {
      const row = body.insertRow();
      for (const [i, value] of values.entries()) {
        const cell = document.createElement(i === 0 ? "th" : "td");
        if (i === 0) cell.scope = "row";
        cell.textContent = value;
        row.append(cell);
      }
    }
    wrap.append(table);
    entry.querySelector("summary").after(wrap);
  }

  function openFigure() {
    const item = document.getElementById(location.hash.slice(1));
    if (item?.tagName === "DETAILS") item.open = true;
  }
  window.addEventListener("hashchange",openFigure);
  openFigure();
})();
