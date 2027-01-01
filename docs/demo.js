"use strict";
{
  const SIZE = 512;
  const LENS = 96; // radius in image pixels
  const $ = (id) => document.getElementById(id);
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const loadImage = (name) =>
    new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error(`Could not load ${name}`));
      image.src = `assets/${name}`;
    });

  /** Red channel of an image, one byte per pixel. */
  async function readPixels(name) {
    const canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(await loadImage(name), 0, 0);
    const rgba = context.getImageData(0, 0, SIZE, SIZE).data;
    return Uint8Array.from({ length: SIZE * SIZE }, (_, i) => rgba[i * 4]);
  }

  /** Label 4-connected areas where `membrane` is below the cut. Returns labels and the size of each area. */
  function findRegions(membrane, cut) {
    const labels = new Int32Array(SIZE * SIZE);
    const stack = new Int32Array(SIZE * SIZE);
    const sizes = [0];
    for (let start = 0; start < labels.length; start++) {
      if (labels[start] || membrane[start] >= cut) continue;
      const label = sizes.length;
      let top = 0, size = 0;
      stack[top++] = start;
      labels[start] = label;
      while (top) {
        const p = stack[--top];
        const x = p % SIZE;
        size++;
        for (const q of [x > 0 ? p - 1 : -1, x < SIZE - 1 ? p + 1 : -1, p - SIZE, p + SIZE]) {
          if (q >= 0 && q < labels.length && !labels[q] && membrane[q] < cut) {
            labels[q] = label;
            stack[top++] = q;
          }
        }
      }
      sizes.push(size);
    }
    return { labels, sizes };
  }

  /** A stable colour per region: it depends on the region's first pixel, not on its number. */
  function regionColours(labels, count) {
    const colours = new Array(count).fill(null);
    for (let p = 0; p < labels.length; p++) {
      const label = labels[p];
      if (label && !colours[label]) {
        const hue = ((p * 2654435761) >>> 0) % 360;
        const f = (n) => {
          const k = (n + hue / 30) % 12;
          return 255 * (0.62 - 0.3 * Math.max(-1, Math.min(k - 3, 9 - k, 1)));
        };
        colours[label] = [f(0), f(8), f(4)];
      }
    }
    return colours;
  }

  /** Paint the slice, tinted by region, with membranes in white. */
  function paint(grey, membrane, cut) {
    const { labels, sizes } = findRegions(membrane, cut);
    const colours = regionColours(labels, sizes.length);
    const image = new ImageData(SIZE, SIZE);
    for (let p = 0; p < labels.length; p++) {
      const colour = colours[labels[p]];
      for (let c = 0; c < 3; c++) image.data[p * 4 + c] = colour ? colour[c] * 0.72 + grey[p] * 0.28 : 255;
      image.data[p * 4 + 3] = 255;
    }
    const canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
    canvas.getContext("2d").putImageData(image, 0, 0);
    return { canvas, sizes };
  }

  const STAGES = {
    down1: ["Edges", "At full size, each channel reacts to small local patterns such as edges and dark spots."],
    down2: ["Outlines and textures", "Half the size. Membranes form a net, and the striped bodies inside some cells light up too."],
    down3: ["Strokes", "A quarter of the size. Channels follow pieces of membrane that run in different directions."],
    down4: ["Structures", "An eighth of the size. Position is rough, but each value draws on a wide neighbourhood."],
    bottom: ["The narrow point", "A sixteenth of the size: the widest view of the slice, and the roughest sense of position."],
    up4: ["Spotting impostors", "The bright shapes are mitochondria. They are as dark as membranes but are not outlines, and the network has learned to tell them apart."],
    up3: ["Two jobs at once", "Some channels hold the mitochondria while others trace the membranes."],
    up2: ["Sharpening", "The size doubles again, and the shapes get crisp borders."],
    up1: ["The outline", "Full size. Membranes are now clean lines around each cell. One last layer turns these channels into a probability per pixel."],
  };

  async function start() {
    const response = await fetch("assets/demo.json");
    if (!response.ok) throw new Error("Could not load assets/demo.json");
    const demo = await response.json();

    // Lens viewer
    const view = $("viewer").getContext("2d");
    const state = { slice: null, layer: "skip", threshold: demo.metrics.skip.threshold, x: 300, y: 220, whole: false };
    const cache = new Map();
    let painted;

    async function getSlice(index) {
      if (!cache.has(index)) {
        cache.set(index, (async () => {
          const [image, grey, skip, noskip, truth] = await Promise.all([
            loadImage(`slice${index}.webp`), readPixels(`slice${index}.webp`), readPixels(`skip${index}.png`),
            readPixels(`noskip${index}.png`), readPixels(`truth${index}.png`),
          ]);
          return { image, grey, skip, noskip, truth };
        })());
      }
      return cache.get(index);
    }

    function draw() {
      view.drawImage(state.slice.image, 0, 0);
      if (state.whole) return void view.drawImage(painted, 0, 0);
      view.save();
      view.beginPath();
      view.arc(state.x, state.y, LENS, 0, 2 * Math.PI);
      view.clip();
      view.drawImage(painted, 0, 0);
      view.restore();
      view.lineWidth = 3;
      view.strokeStyle = "#ff4f93";
      view.stroke();
    }

    function segment() {
      const cut = state.layer === "truth" ? 128 : state.threshold * 255;
      const result = paint(state.slice.grey, state.slice[state.layer], cut);
      painted = result.canvas;
      const cells = result.sizes.filter((size) => size >= 50); // ignore specks
      $("cells").textContent = cells.length;
      $("largest").textContent = `${Math.round((100 * Math.max(0, ...cells)) / SIZE ** 2)}%`;
      $("threshold-value").textContent = state.threshold.toFixed(2);
      $("threshold").disabled = state.layer === "truth";
      draw();
    }

    async function choose(index) {
      state.slice = await getSlice(index);
      for (const button of $("slices").children) button.setAttribute("aria-pressed", button.dataset.index === String(index));
      segment();
      drawWipe();
    }

    function moveLens(x, y) {
      state.x = Math.max(0, Math.min(SIZE, x));
      state.y = Math.max(0, Math.min(SIZE, y));
      draw();
    }
    $("viewer").addEventListener("pointermove", (event) => {
      const box = $("viewer").getBoundingClientRect();
      moveLens(((event.clientX - box.left) / box.width) * SIZE, ((event.clientY - box.top) / box.height) * SIZE);
    });
    $("viewer").addEventListener("keydown", (event) => {
      const step = { ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16] }[event.key];
      if (!step) return;
      event.preventDefault();
      moveLens(state.x + step[0], state.y + step[1]);
    });
    $("threshold").value = state.threshold;
    $("threshold").addEventListener("input", (event) => { state.threshold = Number(event.target.value); segment(); });
    $("whole").addEventListener("change", (event) => { state.whole = event.target.checked; draw(); });
    for (const radio of document.querySelectorAll("[name=layer]")) {
      radio.addEventListener("change", () => { state.layer = radio.value; segment(); });
    }
    for (const { index } of demo.slices) {
      const button = Object.assign(document.createElement("button"), { type: "button" });
      button.dataset.index = index;
      button.setAttribute("aria-label", `Test slice ${index + 1}`);
      button.append(Object.assign(new Image(), { src: `assets/slice${index}.webp`, alt: "" }));
      button.addEventListener("click", () => choose(index));
      $("slices").append(button);
    }

    // Path through the network
    const drop = (i) => 1 - Math.abs(i - 4) / 4; // 0 at the two ends, 1 at the bottom
    const top = (i) => `calc(${drop(i)} * (clamp(190px, 24vw, 290px) - 56px))`;
    demo.stages.forEach((stage, i) => {
      const button = Object.assign(document.createElement("button"), { type: "button", textContent: `${stage.size} px` });
      button.style.setProperty("--drop", top(i));
      button.addEventListener("click", () => { stop(); showStage(i); });
      $("u").append(button);
      new Image().src = `assets/stage-${stage.name}.webp`;
    });
    const arrows = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    $("u").append(arrows);
    new ResizeObserver(() => {
      const box = $("u").getBoundingClientRect();
      const buttons = [...$("u").querySelectorAll("button")].map((b) => b.getBoundingClientRect());
      const line = (x1, y1, x2, y2, extra) =>
        `<line x1="${x1 - box.left}" y1="${y1 - box.top}" x2="${x2 - box.left}" y2="${y2 - box.top}" stroke="#7f97d6" stroke-width="2" ${extra}/>`;
      const middle = (b) => b.top + b.height / 2;
      arrows.innerHTML =
        buttons.slice(1).map((b, i) => line(buttons[i].left + buttons[i].width / 2, middle(buttons[i]), b.left + b.width / 2, middle(b), "")).join("") +
        [0, 1, 2, 3].map((i) => line(buttons[i].right, middle(buttons[i]), buttons[8 - i].left, middle(buttons[8 - i]), 'stroke-dasharray="3 7"')).join("");
    }).observe($("u"));

    let timer = null, current = 0;
    function showStage(i) {
      current = i;
      const stage = demo.stages[i];
      const [title, text] = STAGES[stage.name];
      $("stage-title").textContent = title;
      $("stage-text").textContent = `${text} ${stage.channels} channels, ${stage.size} by ${stage.size} pixels.`;
      [...$("u").querySelectorAll("button")].forEach((b, j) => b.setAttribute("aria-pressed", i === j));
      $("maps").replaceChildren(...Array.from({ length: demo.maps }, (_, m) => {
        const tile = document.createElement("div");
        tile.style.backgroundImage = `url(assets/stage-${stage.name}.webp)`;
        tile.style.backgroundPosition = `${(m * 100) / (demo.maps - 1)}% 0`;
        return tile;
      }));
    }
    function stop() {
      clearInterval(timer);
      timer = null;
      $("play").textContent = "Play the path";
    }
    $("play").addEventListener("click", () => {
      if (timer) return stop();
      showStage(0);
      $("play").textContent = "Stop";
      timer = setInterval(() => (current < demo.stages.length - 1 ? showStage(current + 1) : stop()), calm ? 3000 : 1500);
    });
    showStage(0);

    // With and without shortcuts
    const wipe = $("wipe-canvas").getContext("2d");
    function drawWipe() {
      const at = ($("divider").value / 100) * SIZE;
      for (const [name, from, width] of [["skip", 0, at], ["noskip", at, SIZE - at]]) {
        const key = `${name}Painted`;
        state.slice[key] ??= paint(state.slice.grey, state.slice[name], demo.metrics[name].threshold * 255).canvas;
        if (width > 0) wipe.drawImage(state.slice[key], from, 0, width, SIZE, from, 0, width, SIZE);
      }
      wipe.fillStyle = "#ff4f93";
      wipe.fillRect(at - 2, 0, 4, SIZE);
    }
    $("divider").addEventListener("input", drawWipe);

    const rows = [["skip", "With shortcuts"], ["noskip", "Without"], ["dark_pixels", "Dark pixels only"]];
    $("bars").innerHTML = [["rand", "Rand score"], ["f1", "Pixel F1"]].map(([key, title]) =>
      `<div><h3>${title}</h3>${rows.map(([name, label]) => {
        const value = Number(demo.metrics[name][key]);
        return `<div class="bar${name === "skip" ? " main" : ""}"><span>${label}</span><i style="width:${value * 100}%"></i><b>${value.toFixed(3)}</b></div>`;
      }).join("")}</div>`).join("");

    const { skip, noskip } = demo.metrics;
    $("verdict").textContent =
      `On this dataset the gap is small: ${skip.rand.toFixed(3)} against ${noskip.rand.toFixed(3)}. With the ideal threshold ` +
      `for each network it disappears: ${skip.rand_ideal_threshold.toFixed(3)} against ${noskip.rand_ideal_threshold.toFixed(3)}.`;

    await choose(demo.slices[2].index);
  }

  start().catch((error) => {
    console.error(error);
    document.querySelector(".intro p").textContent = "The demo images could not be loaded. Serve this folder over HTTP and reload the page.";
  });
}
