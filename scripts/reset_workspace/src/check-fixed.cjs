const {chromium}=require('playwright'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{const b=await chromium.launch({executablePath:'/usr/bin/google-chrome',args:['--enable-unsafe-swiftshader']});try{
 const p=await b.newPage({viewport:{width:1440,height:900}});
 const err=[];
 p.on('pageerror',e=>{console.error(e);err.push(e.message)});p.on('request',r=>{if(!r.url().startsWith('file:'))err.push(r.url())});
 await p.goto(pathToFileURL(process.cwd()+'/waist-ellipse/MZ2603-Waist-Fixed.html').href);
 await p.waitForSelector('body[data-ready="1"]',{timeout:7000});
 const shot=async n=>{await p.evaluate(()=>new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f))));console.log(n,await p.locator('#casePose').textContent(),await p.evaluate(()=>[document.body.scrollWidth,document.body.scrollHeight]));await p.screenshot({path:'work/fixed-'+n+'.png',fullPage:true})};
 await shot('main');assert.equal(await p.locator('input,select').count(),0);assert.equal(await p.locator('.angles .cell').count(),99);
 for(const [s,n] of [['side="0"','left'],['cam="front"','front'],['side="1"','right'],['cam="top"','top'],['side="2"','both-top'],['cam="side"','side']]){await p.locator('[data-'+s+']').click();await shot(n)}
 await p.locator('[data-cam="iso"]').click();await p.setViewportSize({width:390,height:844});await shot('mobile');assert.equal(err.length,0);
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})
