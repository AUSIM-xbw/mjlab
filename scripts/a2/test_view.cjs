"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const [folder, out] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROME || "/usr/bin/google-chrome",args:["--enable-unsafe-swiftshader"]});
  try {
    const page = await browser.newPage({viewport:{width:1370,height:895},offline:true});
    const errors=[];
    page.on("pageerror", e=>{errors.push(String(e));console.error(e)});
    page.on("request", r=>{if (!r.url().startsWith("file:")) errors.push(r.url())});
    await page.goto(pathToFileURL(path.join(folder,"index.html")).href);
    await page.waitForFunction(()=>clip && seen===Math.min(3,clip.models.length));
    const stats=await page.evaluate(()=>({meshes:mesh.geometry.size,nodes:MZ2603.links.length,triangles:MZ2603.triangles,path:mesh.gl?"WebGL2":"CPU",models:layers.map(l=>l.select.value),frames:clip.frames,targets:TARGETS.length}));
    assert(stats.meshes===22 && stats.triangles>20000 && stats.frames===stats.targets);
    const snapshot=()=>page.evaluate(()=>$("scene").toDataURL());
    const frame0=await snapshot();
    await page.click("#targets");assert.notEqual(await snapshot(),frame0);
    await page.click("#targets");await page.click("#forward");assert.equal(await page.evaluate(()=>cursor),1);
    await page.click("#back");assert.equal(await page.evaluate(()=>cursor),0);
    await page.locator("#layers input").first().uncheck();assert.equal(await page.evaluate(()=>seen),Math.min(3,stats.models.filter(Boolean).length)-1);
    await page.locator("#layers input").first().check();
    await page.click("#play");await page.waitForFunction(()=>cursor>3);await page.click("#play");
    let maxMM=0;
    for (const s of JSON.parse(fs.readFileSync(path.join(folder,"checks.json")))){
      if (!stats.models.includes(s.model))continue;
      const mm=await page.evaluate(s=>{
        jump(s.frame);
        const f=frame(s.model,cursor);
        const links=forwardLinks(f);
        return Math.max(...wristIndex.map((idx,i)=>Math.hypot(...links[idx].p.map((u,j)=>u-s.wrists[i][j]))*1000));
      },s);
      maxMM=Math.max(maxMM,mm);
    }
    assert(maxMM<0.005);assert.deepEqual(errors,[]);
    await page.evaluate(()=>{jump(Math.floor(clip.frames/2));refit(true)});
    assert.notEqual(await snapshot(),frame0);
    await page.screenshot({path:out+".png",fullPage:true});
    const tour=await page.evaluate(()=>[...new Set(PLAYLIST.map(x=>x.kind))].map(g=>PLAYLIST.filter(x=>x.kind===g).at(-1)));
    for (const c of tour) {
      await page.evaluate(c=>chooseGroup(c.kind,c.key),c);
      await page.waitForFunction(c=>clip && clip.key===c.key && TARGETS.length===c.frames,c);
      assert(await page.evaluate(c=>{
        jump(c.frames-1);
        if (c.models.length>3) {
          layers[0].select.value=c.models.at(-1);
          drawSpace();
          if (!frame(c.models.at(-1),0)) return false;
        }
        return cursor===c.frames-1 && seen>0;
      },c));
    }
    assert.deepEqual(errors,[]);
    const result={...stats,maxMM,errors,offline:true,steps:true,layers:true,animation:true,switch_checked:tour.map(c=>c.key)};
    fs.writeFileSync(out+".json",JSON.stringify(result,null,2));
    console.log(result);
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
