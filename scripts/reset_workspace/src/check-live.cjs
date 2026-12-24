const {chromium}=require('playwright');
const fs=require('node:fs'),assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--enable-unsafe-swiftshader']});
 try{
  const p=await b.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
  p.setDefaultTimeout(30000);
  const errors=[],report={};
  p.on('pageerror',e=>{console.log('ERROR',e);errors.push(e.message)});
  p.on('console',e=>{if(e.type()==='error'){console.log(e.text());errors.push(e.text())}});
  p.on('request',req=>{if(!/^(http:\/\/127\.0\.0\.1:22603\/|blob:|data:)/.test(req.url()))errors.push('External '+req.url())});
  await p.goto('http://127.0.0.1:22603/');
  const settle=()=>p.evaluate(()=>new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f))));
  const done=async()=>{await p.waitForSelector('#mw26[data-loaded="1"][data-busy="false"]');await settle()};
  const read=q=>p.locator(q).first().textContent();
  const input=q=>p.locator(q).inputValue();
  const status=async name=>{await done();report[name]=await p.evaluate(()=>['kept','statkey','mode','witness','nearest','compare','feedback'].map(i=>document.getElementById(i).textContent));console.log(name,report[name].join(' | '))};
  const snap=async(name)=>{await done();await p.screenshot({path:'work/live-'+name+'.png',fullPage:true})};
  const click=async q=>{await p.locator(q).first().click();await done()};
  const field=async(k,x)=>{const f=p.locator('#t'+k);await f.fill(String(x));await f.press('Enter');await done();assert.equal(await f.inputValue(),String(x))};
  const save=async(q,n)=>{const [a]=await Promise.all([p.waitForEvent('download'),click(q)]);await a.saveAs('work/live-'+n);return fs.readFileSync('work/live-'+n,'utf8')};
  const json=async n=>JSON.parse(await save('#export',n+'.json'));
  await status('reset');assert.equal(await read('#nearest'),'61.9');assert.match(await read('#kept'),/5,233/);
  await snap('default');let a=await json('default');assert.equal(a.left.counts['保留点'],5233);assert.equal(a.left.locked_waist.gained,1478);
  await click('#compareToggle');await status('gains');await snap('gains');assert.match(await read('#mode'),/新增/);
  await click('#compareToggle');
  await click('#zero');await status('zero');assert.match(await read('#kept'),/3,755/);
  await field('yaw',15);await field('pitch',10);await status('bent');assert.match(await read('#kept'),/3,178/);
  await click('[data-layer="caps"]');await snap('bent');
  await click('[data-layer="caps"]');await click('[data-panel="rot"]');
  await field('rpy0',12);await field('rpy1',10);await field('rpy2',-15);
  await status('turn');await snap('turn');
  const rot=await json('turn');assert.deepEqual(rot.settings.rpy,[[12,10,-15],[-12,10,15]]);
  assert.deepEqual(rot.preview.waist_deg,[15,10,0]);
  assert.ok(rot.left.preview.rpy_delta_deg.every((v,j)=>Math.abs(v-rot.settings.rpy[0][j])<.01));
  await click('aside [data-select="1"]');await click('#linkRot + span');await field('rpy0',-8);
  await click('[data-rot="range"]');await status('rotateRange');await snap('rotRange');
  await field('spread1',10);await click('aside [data-select="0"]');assert.equal(await input('#trpy0'),'12');
  await click('#defaults');await click('[data-panel="rot"]');await click('[data-rot="range"]');await status('combined');
  const both=await json('combined');assert.equal(both.query.rotations[0].length,27);assert.equal(both.query.hips.length,9);
  assert.ok(both.left.counts['保留点']>5233);
  const csv=(await save('#csv','combined.csv')).trim().split('\n');
  assert.equal(csv.length-1,both.left.counts['保留点']+both.right.counts['保留点']);
  for(const line of csv.slice(1)){const c=line.split(',');assert.equal(c.length,29);assert(+c[13]>5)}
  const restore=async file=>{const old=await p.locator('#mw26').getAttribute('data-revision');await p.locator('#file').setInputFiles(file);await p.waitForFunction(v=>document.querySelector('#mw26').dataset.revision!==v,old);await done()};
  await click('#zero');await restore('work/live-turn.json');
  assert.deepEqual(await json('restored'),rot);
  await click('#defaults');await click('[data-hold="hold"]');await status('hold');assert.match(await read('#kept'),/5,187/);
  await click('[data-layer="map"]');const canvas=p.locator('#map');
  async function pick(x,y,s=0){
   const {width:w,height:h}=await canvas.boundingBox(),k=Math.min((h-44)/19,(w-54)/19);
   await canvas.click({position:{x:w/2-(s?-1:1)*(1+y)*k,y:h/2+(1-x)*k}});await done();
  }
  await pick(3,0);assert.match(await read('#pose0'),/X502/);
  await click('aside [data-select="1"]');await pick(0,2,1);await status('pair');await snap('pair');
  const pair=await json('pair');assert.deepEqual(pair.query.pins.map(x=>x.d),[[60,0,0],[0,-40,0]]);
  assert.match(await read('#pose0'),/X502/);assert.match(await read('#pose1'),/Y-271/);
  await save('#csv','pair.csv');await click('#home');await restore('work/live-pair.json');
  assert.deepEqual(await json('pair-restored'),pair);
  await click('#closemap');await click('[data-waist="fixed"]');await field('pitch',45);await field('yaw',60);await status('impossible');await snap('impossible');
  assert.equal(await read('#nearest'),'—');
  await click('#defaults');await click('[data-n="5"]');await field('yawHi',35);await status('asymmetric');
  await click('[data-panel="box"]');await click('[data-shape="ellipsoid"]');await field(1,300);await status('ellipsoid');
  await click('#defaults');await restore('src/fixtures/MZ2603-Reset-Workspace-default.json');await status('v1');assert.match(await read('#kept'),/3,755/);
  await click('#defaults');
  const handle=p.locator('.handle').nth(5),{x,y,width,height}=await handle.boundingBox();
  await p.mouse.move(x+width/2,y+height/2);await p.mouse.down();await p.mouse.move(x+width/2,y+height/2-36,{steps:3});await p.mouse.up();await done();
  assert(+(await input('#t5'))>200);await click('#defaults');
  await click('[data-layer="bounds"]');await click('[data-layer="blocked"]');await click('[data-layer="solo"]');
  const ctl=p.locator('#renderer canvas'),tag=await p.locator('.handtag').first().boundingBox(),area=await ctl.boundingBox();
  await ctl.click({position:{x:tag.x+tag.width/2-38-area.x,y:tag.y+tag.height/2+15-area.y}});await done();
  await status('surface');assert.match(await read('#mode'),/预览/);
  await click('#defaults');
  for(const [width,height] of [[1920,1080],[1366,768],[1024,720],[736,820],[390,844],[320,600]]){
   await p.setViewportSize({width,height});await settle();
   const widths=await p.evaluate(()=>[document.body.scrollWidth,document.body.scrollHeight]);
   console.log('viewport',width,...widths);assert.equal(width,widths[0]);
   if([1024,390,320].includes(width))await snap('narrow'+width);
  }
  assert.equal(errors.length,0);report.errors=errors;
  fs.writeFileSync('work/live-browser.json',JSON.stringify(report,null,2));console.log('Browser checks complete');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
