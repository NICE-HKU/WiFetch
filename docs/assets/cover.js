(() => {
  "use strict";

  // An isometric illustration of incoming signals and the receiver's GPU package.
  const canvas = document.getElementById("cover-art");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const background = document.createElement("canvas");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const signals = [];
  let visible = false;
  let frame = 0;

  function pulse(now) {
    ctx.save();
    ctx.resetTransform();
    ctx.globalCompositeOperation = "copy";
    ctx.drawImage(background, 0, 0);
    ctx.restore();
    ctx.save();
    ctx.fillStyle = "#cefbff";
    ctx.shadowColor = "#66edff";
    ctx.shadowBlur = 8;
    signals.forEach((points, i) => {
      const t = (now / 3600 + i / 3) % 1;
      const j = t * (points.length - 1);
      const k = Math.floor(j);
      const [x, y] = points[k];
      const [dx, dy] = points[k + 1];
      ctx.globalAlpha = Math.min(1, 5 * t, 10 * (1 - t));
      ctx.beginPath();
      ctx.arc(x + (dx - x) * (j - k), y + (dy - y) * (j - k), 3.05, 0, 2 * Math.PI);
      ctx.fill();
    });
    ctx.restore();
    frame = requestAnimationFrame(pulse);
  }

  function updateMotion() {
    cancelAnimationFrame(frame);
    if (visible && !document.hidden && !reduced.matches) frame = requestAnimationFrame(pulse);
  }

  function paint() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const scale = Math.min(width / 540, height / 364);
    ctx.translate((width - 540 * scale) / 2, (height - 364 * scale) / 2);
    ctx.scale(scale, scale);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    function iso(x, y, z = 0) { return [325 + (x - y) * .92, 237 + (x + y) * .435 - z]; }
    function shape(points, stroke, fill, weight = 1) {
      ctx.beginPath();
      points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      if (fill) { ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = weight; ctx.stroke(); }
    }
    function circuit(points, color, weight = 1) {
      shape(points.map(p => iso(...p)), color, null, weight);
    }
    function square(x, y, radius, z) {
      return [[x-radius,y-radius],[x+radius,y-radius],[x+radius,y+radius],[x-radius,y+radius]].map(p => iso(...p,z));
    }
    function slab(radius, bottom, top, surface, side, edge) {
      const base = square(0, 0, radius, bottom), face = square(0, 0, radius, top);
      shape([face[1],face[2],base[2],base[1]],edge,side,.8);
      shape([face[2],face[3],base[3],base[2]],edge,"#102c40",.8);
      shape(face,edge,surface,1.1);
    }
    const light = ctx.createRadialGradient(318,202,10,318,202,188);
    light.addColorStop(0,"rgba(55,175,196,.20)");
    light.addColorStop(.65,"rgba(31,122,154,.08)");
    light.addColorStop(1,"rgba(31,122,154,0)");
    ctx.fillStyle=light; ctx.fillRect(80,0,460,364);

    for (let n=-210; n<=210; n+=20) {
      circuit([[n,-198],[n,198]],"rgba(100,194,215,.105)",.72);
      circuit([[-198,n],[198,n]],"rgba(100,194,215,.105)",.72);
    }
    for (let lane=0; lane<12; lane++) {
      const start=-65+lane*11;
      for (const flip of [false,true]) {
        const run=[[start,82],[start,98+lane%3*6],[start+22,120+lane%3*6],[start+22,150+lane%4*9]];
        const route=flip ? run.map(([x,y])=>[y,x]) : run;
        circuit(route,"rgba(91,182,199,"+(.22+lane%3*.07)+")",.9);
        const [x,y]=iso(...route[3]);
        ctx.beginPath();ctx.arc(x,y,1.8,0,Math.PI*2);ctx.strokeStyle="#4b8799";ctx.stroke();
      }
    }

    // Closely spaced wavefronts narrow into the input side of the package.
    signals.length = 0;
    for (let lane=0; lane<41; lane++) {
      const k=lane/40;
      const end=iso(-76,-57+108*k,26);
      const points=[];
      for (let i=0;i<=125;i++) {
        const t=i/125;
        const x=-30+(end[0]+30)*t;
        const y=135+96*k + (end[1]-135-96*k)*t +
          (47+22*Math.sin(k*Math.PI))*Math.sin(2.6*Math.PI*t+.95-2.1*k)*Math.sin(Math.PI*t) -
          16*Math.sin(5*t+3*k)*(1-t);
        points.push([x,y]);
      }
      const high=lane%10===0;
      const ink=ctx.createLinearGradient(-20,0,end[0],0);
      ink.addColorStop(0,"rgba(88,199,222,0)");
      ink.addColorStop(.35,high?"rgba(128,236,244,.70)":"rgba(81,190,211,.32)");
      ink.addColorStop(.78,high?"rgba(152,242,245,.88)":"rgba(75,188,213,.52)");
      ink.addColorStop(1,"rgba(78,183,211,.52)");
      shape(points,ink,null,high?1.45:.77);
      if (lane === 0 || lane === 20 || lane === 40) signals.push(points);
    }

    slab(84,0,5,"#133447","#0c2435","#417485");
    for (let pin=-68;pin<=68;pin+=6) {
      for (const sign of [-1,1]) {
        circuit([[pin,sign*72,7],[pin,sign*80,7]],"#6d9eaa",1.9);
        circuit([[sign*72,pin,7],[sign*80,pin,7]],"#6d9eaa",1.9);
      }
    }
    slab(70,6,14,"#1b4255","#1c3c4d","#6596a0");
    slab(62,14,22,"#133544","#214456","#679eab");
    const cover=ctx.createLinearGradient(220,130,392,245);
    cover.addColorStop(0,"#3c7380");cover.addColorStop(.47,"#19485c");cover.addColorStop(1,"#113247");
    slab(54,23,34,cover,"#214353","#83b7bf");
    const face=square(0,0,48,34.2);
    shape([...face,face[0]],"#8bc4cb",null,.7);
    const inset=square(0,0,32,34.5);
    shape(inset,"#74a5ae","#14384d",.8);
    ctx.save();
    const origin=iso(0,0,35);
    ctx.transform(.92,.435,-.92,.435,origin[0],origin[1]);
    ctx.fillStyle="#d5f3f3";ctx.font="600 21px 'Segoe UI', sans-serif";
    ctx.textAlign="center"; ctx.textBaseline="middle"; ctx.fillText("GPU",0,1);
    ctx.restore();
    for (const [x,y] of [[-72,-72],[72,-72],[72,72],[-72,72]]) {
      const pos=iso(x,y,5.5);ctx.beginPath();ctx.ellipse(...pos,2.5,1.2,0,0,Math.PI*2);
      ctx.strokeStyle="#80aab2";ctx.lineWidth=.9;ctx.stroke();
    }
    background.width = canvas.width;
    background.height = canvas.height;
    background.getContext("2d").drawImage(canvas, 0, 0);
  }
  new ResizeObserver(paint).observe(canvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    updateMotion();
  }).observe(canvas);
  reduced.addEventListener("change", updateMotion);
  document.addEventListener("visibilitychange", updateMotion);
  paint();
})();
