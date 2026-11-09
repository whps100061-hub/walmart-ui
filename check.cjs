const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
const els=new Map();function el(id){if(!els.has(id)){let value=['model'].includes(id)?'LGBM':'';els.set(id,{value,style:{},options:[{value:'LGBM'}],classList:{toggle(){}},click(){},innerHTML:''})}return els.get(id)}
const ctx=vm.createContext({document:{getElementById:el,querySelectorAll:()=>[]},console,Map,Set,Date,Blob,URL,setTimeout,clearTimeout,window:{}});
vm.runInContext(fs.readFileSync('dist/app.js','utf8'),ctx);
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
