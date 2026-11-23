const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
const els=new Map();function el(id){if(!els.has(id)){let value=['model'].includes(id)?'LGBM':'';els.set(id,{value,style:{},options:[{value:'LGBM'}],classList:{toggle(){}},click(){},innerHTML:''})}return els.get(id)}
const ctx=vm.createContext({document:{getElementById:el,querySelectorAll:()=>[]},console,Map,Set,Date,Blob,URL,setTimeout,clearTimeout,window:{}});
vm.runInContext(fs.readFileSync('dist/app.js','utf8'),ctx);
assert.equal(vm.runInContext('rows.length',ctx),0);
vm.runInContext(fs.readFileSync('tests/fixture.js','utf8'),ctx);
assert.match(el('content').innerHTML,/銷售趨勢與預測區間/);
for(const page of ['segments','models','data','flow']){vm.runInContext(`page='${page}';render()`,ctx);assert.ok(el('content').innerHTML.length>300)}
const result=vm.runInContext(String.raw`(()=>{const cols=Object.keys(rows[0]);const csv=[cols.join(','),...rows.map(r=>cols.map(k=>r[k]).join(','))].join('\n');const parsed=validateCSV(csv);let duplicate=false;try{validateCSV(csv+'\n'+csv.split('\n')[1])}catch(e){duplicate=true}const before=metrics(parsed,'LGBM');$('store').value='1';$('dept').value='2';const count=filtered().length;return {length:parsed.length,duplicate,count,mae:before.mae}})()`,ctx);
assert.equal(result.length,216);assert.equal(result.count,24);assert.equal(result.duplicate,true);assert.ok(result.mae>0);console.log('PASS: five page renders, CSV round trip, duplicate rejection, combined filters, metric calculation');
const windowResult=vm.runInContext(`(()=>{
  const selected=filtered();
  const w=weeklyWindow(selected,'HW');
  cutoff=w.next[2].date;
  const tail=weeklyWindow(selected,'HW');
  return [w.past.length,w.next.length,w.past.at(-1).date < w.next[0].date,tail.next.length,tail.next[0].mid===selected.at(-2).P50_HW];
})()`,ctx);
assert.deepEqual(Array.from(windowResult),[8,4,true,2,true]);
console.log('PASS: history and forecast windows, end-of-series cutoff, model values');
ctx.document.querySelector=el;
vm.runInContext(fs.readFileSync('dist/explore.js','utf8'),ctx);
vm.runInContext(`page='explore';render()`,ctx);
assert.match(el('content').innerHTML,/選擇要分析的表格/);
const report=vm.runInContext(String.raw`(()=>{
  const data=decodeTable('部門;銷售;目標;備註\r\n甲;120;100;"活動,含""引號""\n次日"\r\n乙;-4;0;退貨\r\n甲;;40;待補','業績.csv');
  for(const format of ['csv','tsv','json']){
    const copy=decodeTable(encodedTable(data.columns,data.records,format),'out.'+format);
    if(JSON.stringify(copy.records)!==JSON.stringify(data.records))throw Error(format+' round trip');
  }
  dataset=data;settings={group:0,metric:1,compare:2,query:'甲',offset:0};
  const g=selection(data,settings).ranked[0];render();
  return [g.count,g.valid,g.value,g.pairDelta,g.pairs];
})()`,ctx);
assert.deepEqual(Array.from(report),[2,1,120,20,1]);
assert.match(el('content').innerHTML,/活動,含&quot;引號/);
console.log('PASS: custom columns, three file formats, quoted multiline cells, filtered comparisons and missing values');
ctx.XLSX=require('./dist/vendor/xlsx.full.min.js');
ctx.TextDecoder=TextDecoder;
el('wizard').showModal=function(){this.open=true};
el('wizard').close=function(){this.open=false};
vm.runInContext(fs.readFileSync('dist/import.js','utf8'),ctx);
async function checkImportFlow(){
  el('import').onclick();
  assert.equal(el('wizard').open,true);
  el('encoding').value='utf-8';
  const bytes=Buffer.from('部門,銷售,目標\n甲,120,100\n乙,80,90');
  ctx.testFile={name:'業績.csv',size:bytes.length,arrayBuffer:async()=>bytes};
  await vm.runInContext('loadImport(testFile)',ctx);
  assert.match(el('import-preview').innerHTML,/確認匯入並分析/);
  el('mode').value='general';
  el('apply').onclick();
  assert.equal(el('wizard').open,false);
  assert.equal(vm.runInContext('dataset.records.length',ctx),2);
  const book=ctx.XLSX.utils.book_new();
  ctx.XLSX.utils.book_append_sheet(book,ctx.XLSX.utils.aoa_to_sheet([['部門','銷售'],['甲',120]]),'營收');
  for(const bookType of ['xlsx','biff8']){
    el('import').onclick();
    el('sheet').value='0';
    const file=ctx.XLSX.write(book,{type:'buffer',bookType});
    ctx.testFile={name:'營收.'+(bookType==='xlsx'?'xlsx':'xls'),size:file.length,arrayBuffer:async()=>file};
    await vm.runInContext('loadImport(testFile)',ctx);
    assert.match(el('import-preview').innerHTML,/營收/);
    el('mode').value='general';
    el('apply').onclick();
    assert.equal(vm.runInContext('dataset.records[0][1]',ctx),'120');
  }
  el('import').onclick();
  ctx.testFile={name:'錯誤.pdf',size:20};
  await vm.runInContext('loadImport(testFile)',ctx);
  assert.match(el('dialog-error').textContent,/支援 XLSX/);
  assert.equal(el('import-preview').innerHTML,'');
  assert.equal(vm.runInContext('dataset.records[0][1]',ctx),'120');
  console.log('PASS: import button → CSV/XLSX/XLS preview → confirm → analysis; persistent error preserves prior dataset');
}
const lstmCheck=vm.runInContext(`(()=>{
  const original=rows;
  $('model').value='LSTM';
  page='overview';render();
  const chart= $('content').innerHTML.includes('LSTM-Q');
  page='models';render();
  const compare=$('content').innerHTML.includes('<td>LSTM-Q</td>');
  const csv=encodedTable(Object.keys(rows[0]),rows.map(r=>Object.values(r)),'csv');
  const imported=validateCSV(csv);
  const retained=imported[0].P50_LSTM===rows[0].P50_LSTM;
  rows=original.map(({P10_LSTM,P50_LSTM,P90_LSTM,...r})=>r);
  options();
  const fallback=$('model').value==='LGBM';
  const unavailable=$('model').innerHTML.includes('LSTM-Q（未提供預測資料）');
  const legacy=validateCSV(encodedTable(Object.keys(rows[0]),rows.map(r=>Object.values(r)),'csv')).length;
  rows=original;options();
  return [chart,compare,retained,fallback,unavailable,legacy];
})()`,ctx);
assert.deepEqual(Array.from(lstmCheck),[true,true,true,true,true,216]);
console.log('PASS: LSTM chart, comparison, import/export, and legacy two-model fallback');
const formalCheck=vm.runInContext(`(()=>{
  const original=rows, oldCutoff=cutoff;
  ['store','dept','xyz'].forEach(k=>$(k).value='');
  cutoff='';
  const groups=scopeForecasts('LSTM');
  const total=g=>g.records.reduce((s,r)=>s+r.P50_LSTM,0);
  const balance=Math.abs(total(groups[0])-groups.slice(1).reduce((s,g)=>s+total(g),0))<0.0001;
  $('store').value='2';$('dept').value='3';$('model').value='LSTM';
  const exported=queryExport();
  const isolated=exported.records.every(r=>r[0]===2 && r[1]===3) && exported.records.length===4;
  rows=filtered().map((r,i)=>({...r,Weekly_Sales:i>=20?null:r.Weekly_Sales}));
  const csv=encodedTable(Object.keys(rows[0]),rows.map(r=>Object.values(r)),'csv');
  rows=validateCSV(csv);
  const window=weeklyWindow(rows,'LSTM');
  const metric=metrics(rows,'LSTM').mae;
  const observed=metrics(rows.slice(0,20),'LSTM').mae;
  page='overview';render();
  const noInvalid=!/NaN|Infinity/.test($('content').innerHTML);
  const future=window.next[0].date===rows[20].Date && rows[20].Weekly_Sales===null;
  const noActualChart=decisionChart([],window.next);
  rows=original;cutoff=oldCutoff;
  return [balance,isolated,future,metric===observed,noInvalid,!/NaN|Infinity/.test(noActualChart)];
})()`,ctx);
assert.deepEqual(Array.from(formalCheck),[true,true,true,true,true,true]);
console.log('PASS: overall equals XYZ totals, isolated store/department export, future missing actuals excluded from metrics');
checkImportFlow().catch(error=>{console.error(error);process.exitCode=1});
