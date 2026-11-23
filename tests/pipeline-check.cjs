const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
const elements=new Map();const element=id=>{if(!elements.has(id))elements.set(id,{value:id==='model'?'LGBM':'',options:[{value:'LGBM'}],classList:{toggle(){}},style:{},innerHTML:'',textContent:'',disabled:false});return elements.get(id)};
const context=vm.createContext({document:{getElementById:element,querySelector:element,querySelectorAll:()=>[]},console,Map,Set,Date,Blob,URL,TextDecoder,setTimeout,clearTimeout,window:{},fetch:async()=>{throw Error('No service in unit tests')}});
for(const file of ['app.js','explore.js','import.js','pipeline.js'])vm.runInContext(fs.readFileSync('dist/'+file,'utf8'),context);
assert.match(element('content').innerHTML,/等待真實模型結果/);
vm.runInContext(fs.readFileSync('tests/fixture.js','utf8'),context);
const values=vm.runInContext(`(()=>{page='overview';cutoff=rows[0].Date;render();const initial=$('content').innerHTML; $('store').value='2';$('dept').value='3';render(); const exported=queryExport(); const duplicate={name:'one',columns:['Store','Dept','Date','Weekly_Sales','IsHoliday'],records:[[1,1,'2011-11-04',100,true]]};let rejected=false;try{inspectBatch([duplicate,duplicate])}catch{rejected=true};return [initial.includes('STL + Holt-Winters'),initial.includes('LSTM-Q'),(initial.match(/<polygon/g)||[]).length,exported.records.every(r=>r[0]===2&&r[1]===3),exported.records.length,rejected,!/NaN|Infinity/.test($('content').innerHTML)]})()`,context);
assert.deepEqual(Array.from(values),[true,true,7,true,4,true,true]);
console.log('PASS: empty startup, seven ribbon charts, store/department isolation, duplicate batch protection');
