$("targets").onchange = drawSpace;
function drawTargets(camera, tick) {
  const { g, project, triad, line } = camera;
  g.save();
  TARGETS[tick].forEach((pose, i) => {
    const center = project(pose.slice(0, 3));
    const color = "#9035b2";
    if ($("trail").checked) {
      let last = center;
      for (let k = tick - 2; k >= Math.max(0, tick - 64); k -= 2) {
        const p = project(TARGETS[k][i].slice(0, 3));
        line(last, p, color + "b0", 2.2);
        last = p;
      }
    }
    g.beginPath();
    g.arc(center[0], center[1], 6, 0, Math.PI * 2);
    g.fillStyle = "#ffffffd0";
    g.fill();
    g.lineWidth = 2.4;
    g.strokeStyle = color;
    g.stroke();
    triad(center, Spatial.axes(pose.slice(3)), 34, false);
    g.font = "bold 12px sans-serif";
    g.fillStyle = color;
    g.fillText(i ? "R" : "L", center[0] - 14, center[1] - 10);
  });
  g.restore();
}
