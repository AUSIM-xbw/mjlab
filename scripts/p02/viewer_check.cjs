"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs");
const assert=require("node:assert/strict");
const [url,out]=process.argv.slice(2);
fs.mkdirSync(out,{recursive:true});
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME||"/usr/bin/google-chrome",args:["--enable-unsafe-swiftshader"]});
  const p=await browser.newPage({viewport:{width:1490,height:990},locale:"zh-CN"});
  const errors=[];
  p.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
  p.on("request",r=>{if(!r.url().startsWith(url))errors.push(r.url())});
  p.on("console",m=>{if(m.type()==="error")console.error(m.text())});
  p.setDefaultTimeout(120000);
  async function capture(k){await p.screenshot({path:out+"/"+k+".png"})}
  async function nav(id){await p.click('[data-ref="'+id+'"]')}
  try{
    await p.goto(url);
    await p.waitForFunction(()=>window.eval('!!grid && grid.total>0'));
    await capture('coverage');
    let res=p.waitForResponse(r=>r.url().includes('/api/cloud?')&&r.url().includes('suite=D2'));
    await p.selectOption('#filters [data-filter="suite"]','D2');
    await p.click('#refresh');assert((await res).ok());await p.waitForFunction(()=>document.getElementById('notice').hidden);
    const filtered=await p.evaluate(()=>grid.total);
    assert(filtered>0);
    await nav('native');await p.waitForSelector('.rowLink');
    await p.selectOption('#searchFields [data-filter="pair"]','C6');
    await p.click('#search');
    await p.waitForFunction(()=>document.querySelector('#records tbody td:nth-child(4)')?.innerText==='C6');
    await capture('teacher');
    const uid=await p.locator('.rowLink').first().innerText();
    await p.locator('.rowLink').first().click();
    await p.waitForFunction(id=>document.getElementById('scene').dataset.robots==='2'&&document.getElementById('jumpId').value===id,uid);
    await capture('pair');
    await nav('forks');await p.waitForFunction(()=>document.querySelector('.rowLink')?.innerText.includes('-A'));
    await p.selectOption('#searchFields [data-filter="part"]','waist');await p.click('#search');
    await p.waitForFunction(()=>[...document.querySelectorAll('#records tbody td:nth-child(3)')].every(x=>x.innerText==='腰部'));
    await p.click('#records th:nth-child(5)');
    await p.waitForFunction(()=>{const r=[...document.querySelectorAll('#records tbody td:nth-child(5)')].map(x=>+x.innerText);return r.length>=2&&r[0]>=r[1]&&r[0]===Math.max(...r)});
    await capture('recovery');
    await p.locator('.rowLink').first().click();
    await p.waitForFunction(()=>document.getElementById('scene').dataset.robots==='3');
    const playback=await p.evaluate(()=>{
      const i=clip.pulse+16;
      $('timeline').value=i;$('timeline').dispatchEvent(new Event('input'));
      const z=clip.layers[1];
      return {id:clip.id,meshes:MZ2603.meshCount,triangles:MZ2603.triangles,links:forwardLinks(joints(z,i)).length,gl:!!mesh.gl,k:clip.start+i,i,angle:joints(z,i)[0],request:command(z,i,+$('joint').value),root:clip.start,trace:+$('request').dataset.tick,tick:+$('scene').dataset.tick,clock:$('clock').innerText,mask:$('poses').innerText,table:$('values').innerText};
    });
    console.log(JSON.stringify(playback).slice(0,300));assert.equal(playback.meshes,22);assert.equal(playback.trace,playback.i);assert.equal(playback.tick,playback.i);
    assert(playback.clock.includes("k "+playback.k));assert(playback.table.includes(playback.request.toLocaleString('zh-CN',{maximumFractionDigits:2})));
    await capture('overlay');
    await p.click('#next');
    assert.equal(await p.inputValue('#timeline'),String(playback.i+1));await p.click('#back');
    await p.locator('#layers input').first().uncheck();await p.locator('#layers input').last().uncheck();
    assert.equal(await p.getAttribute('#scene','data-robots'),'1');
    await p.selectOption('#speed','.05');await p.click('#play');await p.waitForFunction(i=>+$('timeline').value>i,playback.i);
    await p.click('#play');
    await p.fill('#jumpId',uid);await p.click('#open');await p.waitForFunction(id=>clip.id===id,uid);
    const failure=await p.evaluate(()=>info.clips.find(x=>x.event==="failure"&&x.id));
    if(failure){
      await p.fill('#jumpId',failure.id);await p.click('#open');
      await p.waitForFunction(id=>clip.id===id&&!!clip.termination,failure.id);
      const terminal=await p.evaluate(()=>{
        seek(clip.n-1);
        return {n:clip.n,missing:clip.missing,ticks:clip.layers[0].ticks,cursor,text:$('stageText').textContent,robots:+$('scene').dataset.robots};
      });
      assert.equal(terminal.n,terminal.ticks+1);
      assert.equal(terminal.ticks+terminal.missing,4000);
      assert.equal(terminal.cursor,terminal.ticks);
      assert(terminal.robots>0&&terminal.text.includes("提前终止"));
      failure.terminal=terminal;
      await capture("termination");
    }
    assert.deepEqual(errors,[]);
    fs.writeFileSync(out+'/browser.json',JSON.stringify({filtered,uid,playback,errors,failure},null,2));
    console.log('BROWSER PASS');
  }catch(e){
    console.error(await p.locator('#notice').innerText());await capture("error");throw e;
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
