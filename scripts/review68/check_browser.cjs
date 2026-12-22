// Run the actual offline site. Capture exact displayed numbers for a second
// implementation to check against the original NPZs, including fractional lag.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path");
const { createHash } = require("node:crypto");
const { pathToFileURL } = require("node:url");
const [root, out, extent] = process.argv.slice(2);
const url = pathToFileURL(path.resolve(root, "index.html")).href;
const report = {
  tracks: [],
  clips: [],
  errors: [],
  external: [],
  observations: [],
};
const name = (x) => path.resolve(out, x);
fs.mkdirSync(out, { recursive: true });
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    headless: true,
    args: process.env.NO_GL
      ? ["--disable-webgl"]
      : ["--enable-unsafe-swiftshader"],
  });
  try {
    const ctx = await browser.newContext({
      viewport: { width: 1540, height: 984 },
      offline: true,
    });
    const page = await ctx.newPage();
    page.setDefaultTimeout(20000);
    page.on("request", (r) => {
      if (!r.url().startsWith("file:")) report.external.push(r.url());
    });
    page.on("pageerror", (e) => report.errors.push(String(e)));
    page.on("requestfailed", (r) =>
      report.errors.push(r.url().split("/").at(-1)),
    );
    const click = (s) => page.locator(s).first().click();
    const redraw = async () =>
      createHash("sha256")
        .update(await page.evaluate(() => $("scene").toDataURL()))
        .digest("hex");
    const changed = async (action) => {
      const before = await redraw();
      await action();
      assert.notEqual(before, await redraw());
    };
    await page.goto(url);
    await page.waitForFunction(() => !initial && !!file);
    const config = await page.evaluate(() => ({
      lite,
      preview: D.preview,
      rows: source.map((x) => x.id),
      start,
      tick,
      end,
      active,
    }));
    const tag = config.lite ? "preview" : "full";
    report.edition = tag;
    report.chrome = browser.version();
    const view = page.locator("#viewer");
    assert.equal(await page.locator("#error").isVisible(), false);
    assert(!(await view.innerText()).includes("undefined"));
    await view.screenshot({ path: name(tag + "-four.png") });
    report.mesh = await page.evaluate(() => ({
      renderer: meshView.gl ? "WebGL2" : "software",
      nodes: MZ2603.links.length,
      files: MZ2603.meshCount,
      triangles: MZ2603.triangles,
      source: MZ2603.source,
      models: lastRobot.length,
    }));
    const manifest = JSON.parse(fs.readFileSync(path.join(root, "manifest.json"), "utf8"));
    const expected = ["teacher", "baseline", "candidate"].map((role) => manifest.models[role].name);
    report.controllerLayers = await page.evaluate(() =>
      lastRobot.map(({ role, color }) => {
        const key = document.querySelector('#roles [data-role="' + role + '"]');
        const legend = key.querySelector(".swatch");
        return {
          role,
          color,
          legendColor: getComputedStyle(legend).getPropertyValue("--color").trim(),
          label: key.innerText.trim(),
        };
      }),
    );
    assert.deepEqual(report.controllerLayers.map((r) => r.label), expected);
    assert.deepEqual(report.controllerLayers.map((r) => r.color), [
      "#00845b",
      "#2463d3",
      "#ed532d",
    ]);
    for (const r of report.controllerLayers) assert.equal(r.color, r.legendColor);
    assert.equal(report.mesh.models, 3);
    assert.equal(report.mesh.nodes, 24);
    assert.equal(report.mesh.files, 22);
    assert(report.mesh.triangles > 20000);
    const bodiesOn = async (n) =>
      assert.equal(await page.getAttribute("#scene", "data-robots"), String(n));
    await changed(() => click("#robot"));
    await bodiesOn(0);
    await click("#robot");
    await bodiesOn(3);
    await changed(() => click("#paths"));
    await click("#paths");
    await changed(() => click("#armfit"));
    await view.screenshot({ path: name(tag + "-arms.png") });
    await changed(() => click("#handfit"));
    await view.screenshot({ path: name(tag + "-wrist.png") });
    await changed(() => click("#bodyfit"));
    await changed(() => page.selectOption("#camera", "top"));
    await page.selectOption("#camera", "oblique");
    await changed(() => page.locator("#opacity").press("Home"));
    await page.evaluate(() => {
      $("opacity").value = 86;
      drawSpace();
    });
    await click("#expand");
    await page.waitForFunction(
      () =>
        document.fullscreenElement ||
        $("viewer").classList.contains("expanded"),
    );
    await click("#expand");
    await page.waitForFunction(
      () =>
        !document.fullscreenElement &&
        !$("viewer").classList.contains("expanded"),
    );
    for (const j of [1, 2, 3]) {
      await click('#roles [data-role="' + j + '"]');
      await bodiesOn(3 - j);
    }
    for (const j of [1, 2, 3]) await click('#roles [data-role="' + j + '"]');
    await bodiesOn(3);
    // A mesh-only frame must be nonempty. Hide all overlays and legend marks.
    report.mesh.pixelTest = await page.evaluate(() => {
      const test = document.createElement("canvas");
      test.width = $("scene").width;
      test.height = $("scene").height;
      const g = test.getContext("2d", { willReadFrequently: true });
      const cam = { ...scene.prepare(), g };
      const layers = lastRobot.map((robot) => {
        g.clearRect(0, 0, test.width, test.height);
        meshView.draw(cam, [robot], 1);
        const pixels = g.getImageData(0, 0, test.width, test.height).data;
        let n = 0;
        for (let i = 3; i < pixels.length; i += 4) if (pixels[i]) n++;
        return n;
      });
      drawSpace();
      return layers;
    });
    assert(report.mesh.pixelTest.every((n) => n > 2000));
    if (extent === "smoke") {
      await changed(() => click("#next"));
      console.log(tag, report.mesh);
      assert.deepEqual(report.errors, []);
      assert.deepEqual(report.external, []);
      fs.writeFileSync(
        name(tag + "-renderer.json"),
        JSON.stringify(report.mesh, null, 2),
      );
      return;
    }
    // A quarter turn about world Z sends +X to +Y. q and -q coincide.
    const proof = await page.evaluate(() => {
      const q = [0, 0, Math.SQRT1_2, Math.SQRT1_2],
        r = q.map((x) => -x);
      return {
        axes: Spatial.axes(q),
        neg: Spatial.axes(r),
        angle: Spatial.error([0, 0, 0, ...q], [0, 0, 0, ...r])[1],
        ortho: Spatial.error([0, 0, 0, ...q], [0, 0, 0, 0, 0, 0, 1])[1],
      };
    });
    assert.deepEqual(proof.axes, proof.neg);
    assert(
      Math.abs(proof.axes[0][1] - 1) < 1e-12 &&
        Math.abs(proof.axes[1][0] + 1) < 1e-12 &&
        proof.angle === 0 &&
        Math.abs(proof.ortho - 90) < 1e-9,
    );
    report.rotation = proof;
    await changed(() => click("#axes"));
    await click("#axes");
    await changed(() => click("#links"));
    await click("#links");
    await changed(() => click("#tails"));
    await click("#tails");
    for (let j = 0; j < 4; j++) {
      await changed(() => click('#roles [data-role="' + j + '"]'));
      await click('#roles [data-role="' + j + '"]');
    }
    await changed(() => click('[data-hand="both"]'));
    assert.equal(await page.getAttribute("#scene", "data-paths"), "8");
    await view.screenshot({ path: name(tag + "-both.png") });
    const observe = async () => {
      const frame = await page.evaluate(() => {
        const readings = [
          ...document.querySelectorAll("#pose tr[data-role]"),
        ].map((row) => {
          const h = +row.dataset.handread,
            r = +row.dataset.role;
          return {
            r,
            h,
            mm: row.dataset.distance,
            deg: row.dataset.angle,
            sample: row.dataset.sample,
            text: [...row.querySelectorAll("td")].map((x) => x.innerText),
            fk: wrist(r, h, tick),
            action: signal(r, tick, "raw"),
            cmd: signal(r, tick, "qcmd"),
            feedback: signal(r, tick, "q"),
            applied: signal(r, tick, "applied"),
            torque: signal(r, tick, "pitchTau"),
          };
        });
        const robots = lastRobot.map(({ role, links }) => ({
          role,
          q: articulation(role - 1, tick),
          wrists: ["Larm09_link", "Rarm09_link"].map((name) => {
            const b = links.find((x) => x.link.name === name);
            return [...b.p, ...b.q];
          }),
        }));
        return {
          robots,
          offset: file.offset,
          id: track.id,
          tick,
          aligned,
          joint: +$("joint").value,
          readings,
          source: hands.map((_, h) => wrist(0, h, tick)),
          plot: +$("plots").dataset.tick,
          scene: +$("scene").dataset.tick,
          slider: +$("scrub").value,
        };
      });
      assert.equal(frame.robots.length, 3);
      assert.equal(frame.tick, frame.plot);
      assert.equal(frame.tick, frame.scene);
      assert.equal(frame.tick, frame.slider);
      assert.notDeepEqual(frame.source[0], frame.source[1]);
      report.observations.push(frame);
    };
    await observe();
    await changed(() => click('[data-align="1"]'));
    await observe();
    assert.deepEqual(
      report.observations.at(-1).robots,
      report.observations.at(-2).robots,
    );
    await click('[data-align="0"]');
    await click("#next");
    await observe();
    for (let j = 0; j < 3; j++)
      assert.notDeepEqual(
        report.observations.at(-1).robots[j].wrists,
        report.observations[0].robots[j].wrists,
      );
    assert.equal(report.observations.at(-1).tick, config.tick + 1);
    await click("#back");
    await click('[data-hand="left"]');
    assert.equal(await page.getAttribute("#scene", "data-paths"), "4");
    await click('[data-hand="right"]');
    const canvas = page.locator("#scene");
    await canvas.scrollIntoViewIfNeeded();
    const { x, y, width, height } = await canvas.boundingBox();
    const drag = async (button) => {
      await page.mouse.move(x + width / 2, y + height / 2);
      await page.mouse.down({ button });
      await page.mouse.move(x + width / 2 + 43, y + height / 2 + 21, {
        steps: 5,
      });
      await page.mouse.up({ button });
    };
    await changed(() => drag("left"));
    await changed(() => drag("right"));
    await changed(async () => {
      await page.mouse.wheel(0, -90);
      await page.waitForTimeout(100);
    });
    await changed(() => click("#reset"));
    await changed(() => click("#focus"));
    await click("#reset");
    await page.selectOption("#trail", "tail");
    await page.selectOption("#trail", "past");
    await page.selectOption("#trail", "window");
    await page.selectOption("#rate", "0.25");
    await click("#play");
    await page.waitForTimeout(260);
    await click("#play");
    assert.notEqual(await page.evaluate(() => tick), config.tick);
    await click("#zoom");
    assert(
      (await page.evaluate(() => end - start)) < config.end - config.start,
    );
    await click("#full");
    assert(
      await page.evaluate(() => end === file.end && start === file.offset),
    );
    const chart = page.locator("#plots");
    await chart.scrollIntoViewIfNeeded();
    await chart.click({ position: { x: 300, y: 120 } });
    const before = await page.evaluate(() => end - start);
    const box = await chart.boundingBox();
    await page.mouse.move(box.x + 300, box.y + 30);
    await page.mouse.down();
    await page.mouse.move(box.x + 570, box.y + 120, { steps: 4 });
    await page.mouse.up();
    assert((await page.evaluate(() => end - start)) < before);
    await page.selectOption("#group", "right");
    await page.selectOption("#joint", "14");
    await page.selectOption("#signal", "v");
    await observe();
    await click("#reward summary");
    await page.waitForSelector("#terms tbody tr");
    assert.equal(await page.locator("#terms tbody tr").count(), 12);
    await click("#reward summary");
    await click('[data-go="aligned_deg"]');
    assert.equal(
      await page.locator("#view tr[data-id]").count(),
      config.rows.length,
    );
    await page.fill("#search", "2310001");
    assert.equal(await page.locator("#view tr[data-id]").count(), 1);
    await page.fill("#search", "");
    await page.selectOption("#side", "left");
    await page.selectOption("#scope", "common");
    await page.selectOption("#pair", "1");
    await click("#sort");
    await click('[data-tab="behavior"]');
    await page.selectOption("#behavior", "slow_steady");
    await click("#openGroup");
    await page.waitForFunction(() => !!overview || !!file);
    if (!config.lite) {
      await page.waitForFunction(
        () => $("label").value === "slow_steady" && !!active,
      );
      await click("#cases [data-event]");
      await page.waitForFunction(() => !!file && !!active);
    }
    await page.selectOption("#side", "both");
    await click('[data-tab="events"]');
    await page.selectOption("#category", "preview");
    await page.selectOption("#metric", "all");
    for (const id of config.preview) {
      await click('#view [data-event="' + id + '"]');
      await page.waitForFunction(
        (k) => !!file && active?.event_id === k && tick * 5 === active.worst_ms,
        id,
      );
      await observe();
      report.clips.push(id);
      if (id === config.preview[1]) {
        const link = page.url();
        await page.reload();
        await page.waitForFunction(() => !initial && !!file);
        assert.equal(page.url(), link);
      }
    }
    const all = extent === "all";
    let seed = 2603;
    const sample = new Set([2310001, 3050000, 790000, 20000]);
    for (let i = 0; i < 4; i++) {
      seed = (seed * 16807) % 2147483647;
      sample.add(config.rows[seed % config.rows.length]);
    }
    for (const id of all
      ? config.rows
      : [...sample].filter((id) => config.rows.includes(id))) {
      await page.selectOption("#track", String(id));
      await page.waitForFunction(
        (id) => track?.id === id && (lite ? !!overview : !!file) && !active,
        id,
      );
      assert(!(await view.innerText()).includes("undefined"));
      await bodiesOn(3);
      if (config.lite && sample.has(id)) {
        const old = await page.evaluate(() =>
          lastRobot.map((x) => x.links.at(-1).p),
        );
        await page.locator("#previewTime").press("End");
        assert.notDeepEqual(
          old,
          await page.evaluate(() => lastRobot.map((x) => x.links.at(-1).p)),
        );
        if (id === 20000) {
          await click("#previewPlay");
          await page.waitForFunction(() => previewTick > 0 && previewPlaying);
          await click("#previewPlay");
          assert(
            await page.evaluate(
              () => tick > 0 && tick < end && !previewPlaying,
            ),
          );
        }
      }
      if (!config.lite && sample.has(id)) {
        await click('[data-hand="both"]');
        const target = await page.evaluate(
          () => Math.floor(file.end / 8) * 4 * 5,
        );
        await page.fill("#time", String(target));
        await page.locator("#time").press("Enter");
        await page.locator("#time").blur();
        await observe();
        await click('[data-align="1"]');
        await observe();
        await click('[data-align="0"]');
        if (id === 2310001) {
          await page.evaluate(() => seek(0));
          assert.equal(
            await page.evaluate(() => signal(1, tick, "pitchTau")),
            null,
          );
          await page.evaluate(() => seek(end));
          await click('[data-align="1"]');
          await observe();
          await click('[data-align="0"]');
        }
      }
      report.tracks.push(id);
      if (report.tracks.length % 10 === 0)
        console.log(tag, "checked", report.tracks.length);
    }
    const landing = path.join(root, "matched_windows/index.html");
    if (fs.existsSync(landing)) {
      const index = JSON.parse(
        fs.readFileSync(path.join(root, "reward_reconciliation.json"), "utf8"),
      ).matched_windows;
      assert.equal(index.length, 5);
      report.fixed = [];
      for (const row of index) {
        await page.goto(pathToFileURL(path.resolve(landing)).href);
        const link = page.locator(`a[data-window="${row.event_id}"]`);
        assert.equal(await link.getAttribute("href"), row.replay);
        if (row.coverage < 1 || !row.full_context) continue;
        await Promise.all([
          page.waitForURL((u) => u.href.split("#")[0] === url),
          link.click(),
        ]);
        await page.waitForFunction(() => !initial && !!file);
        assert.deepEqual(
          await page.evaluate(() => [
            track.id, side, tick * 5, start * 5, end * 5, file.key,
          ]),
          [
            row.id, row.hand, row.start_ms, row.context_start_ms,
            row.context_end_ms, config.lite ? row.event_id : String(row.id),
          ],
        );
        await observe();
        await click("#next");
        await observe();
        assert.equal(report.observations.at(-1).tick * 5, row.start_ms + 5);
        report.fixed.push(row.event_id);
        if (report.fixed.length === 1) {
          await view.screenshot({ path: name(tag + "-fixed.png") });
          await page.reload();
          await page.waitForFunction(() => !initial && !!file);
          assert.equal(await page.evaluate(() => tick * 5), row.start_ms + 5);
        }
      }
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(100);
    report.mobileOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth - innerWidth,
    );
    await page.screenshot({ path: name(tag + "-mobile.png") });
    assert.deepEqual(report.errors, []);
    assert.deepEqual(report.external, []);
    assert.equal(report.mobileOverflow, 0);
    console.log(
      tag,
      report.tracks.length,
      report.clips.length,
      "observations",
      report.observations.length,
    );
    fs.writeFileSync(name(tag + ".json"), JSON.stringify(report, null, 2));
  } finally {
    if (report.errors.length) console.log(report.errors);
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
