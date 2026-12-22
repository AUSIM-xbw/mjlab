"use strict";
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const [url, dest] = process.argv.slice(2);
  const browser = await chromium.launch({
    executablePath: "/usr/bin/google-chrome", headless: true, args: ["--enable-unsafe-swiftshader"]
  });
  const tab = await browser.newPage({viewport: {width: 1460, height: 960}});
  const errors = [];
  tab.on("pageerror", e=>{errors.push(e.message); console.log(e.message)});
  tab.on("response", r=>{if (r.status()>=400) console.log(r.status(),r.url())});
  try {
    await tab.goto(url,{timeout:120000});
    await tab.waitForFunction(()=>Number(document.querySelector("#scene").dataset.robots)>1,null,{timeout:90000});
    const data=await tab.evaluate(()=>({id:$("case").value,models:layers.map(r=>r.name),meshes:mesh.geometry.size,links:MZ2603.links.length,tick:k,gl:!!mesh.gl}));
    console.log(JSON.stringify(data));
    assert(data.meshes>16 && data.gl);
    await tab.screenshot({path:dest});
    await tab.click("#next");
    await tab.waitForFunction(t=>Number(document.querySelector("#scene").dataset.tick)===t,data.tick+1);
    await tab.click("#layers input");
    await tab.waitForFunction(n=>Number(document.querySelector("#scene").dataset.robots)===n,data.models.length-1);
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
})().catch(err=>{console.error(err);process.exitCode=1});
