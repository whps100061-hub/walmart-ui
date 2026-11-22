const http=require('http'),fs=require('fs'),path=require('path');
const root=path.join(__dirname,'dist');
http.createServer((req,res)=>{const routes={'/':'index.html','/index.html':'index.html','/import.js':'import.js','/vendor/xlsx.full.min.js':'vendor/xlsx.full.min.js','/app.js':'app.js','/explore.js':'explore.js','/notebook-forecast.png':'notebook-forecast.png','/style.css':'style.css'};const file=routes[req.url.split('?')[0]];if(!file){res.writeHead(404);return res.end('Not found')}res.setHeader('Content-Type',{'png':'image/png','html':'text/html; charset=utf-8','js':'text/javascript; charset=utf-8','css':'text/css; charset=utf-8'}[file.split('.').pop()]);fs.createReadStream(path.join(root,file)).pipe(res)}).listen(4173,'127.0.0.1',()=>console.log('Local: http://127.0.0.1:4173'));



