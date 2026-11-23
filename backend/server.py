"""Same-origin UI + one-at-a-time isolated notebook jobs. No uploaded code is executed."""
import hmac
import importlib.util
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / '.runs'
JOBS.mkdir(exist_ok=True)
LOCK = threading.Lock()
active = None
jobs = {}
TOKEN = os.environ.get('TRAINING_TOKEN', '')
HOST = os.environ.get('HOST', '127.0.0.1')
PORT = int(os.environ.get('PORT', '4175'))
PACKAGES = ['numpy','pandas','scipy','statsmodels','sklearn','lightgbm','xgboost','torch','IPython']


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / 'dist'), **kwargs)

    def reply(self, code, value):
        body = json.dumps(value, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        if TOKEN and not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + TOKEN):
            self.reply(401, {'error':'請輸入運算服務的存取密碼。'})
            return False
        return True

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/health':
            missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
            return self.reply(200, {'ready': not missing, 'missing':missing, 'requires_token':bool(TOKEN), 'pipeline':'walmart-original-v3'})
        if path.startswith('/api/jobs/'):
            if not self.authorized():
                return
            parts = path.split('/')
            job = jobs.get(parts[3])
            if not job:
                return self.reply(404, {'error':'任務不存在或服務已重新啟動。'})
            folder, process, _ = job
            status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
            if process.poll() is not None and status['stage'] not in ['done', 'error']:
                status = {'stage':'error', 'error':'運算程序中止；請檢查服務記憶體或管理員日誌。'}
            if len(parts) == 5 and parts[4] == 'result':
                if status['stage'] != 'done':
                    return self.reply(409, {'error':'預測尚未完成。'})
                return self.reply(200, json.loads((folder / 'result.json').read_text(encoding='utf-8')))
            return self.reply(200, status)
        if path.startswith('/api/'):
            return self.reply(404, {'error':'API 不存在。'})
        return super().do_GET()

    def do_POST(self):
        global active
        if urlsplit(self.path).path != '/api/jobs':
            return self.reply(404, {'error':'API 不存在。'})
        if not self.authorized():
            return
        origin = self.headers.get('Origin')
        if origin and urlsplit(origin).netloc != self.headers.get('Host'):
            return self.reply(403, {'error':'請從運算服務本身的網址開啟介面。'})
        if not self.headers.get('Content-Type', '').startswith('application/json'):
            return self.reply(415, {'error':'請使用 JSON 表格資料。'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 120 * 1024 * 1024:
                return self.reply(413, {'error':'整批資料上限為 120 MB。'})
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload.get('tables'), list) or not 1 <= len(payload['tables']) <= 30:
                raise ValueError('請提供 1–30 份表格。')
            with LOCK:
                if active is not None and active.poll() is None:
                    return self.reply(409, {'error':'已有模型運算進行中，請待完成後再提交。'})
                missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
                if missing:
                    return self.reply(503, {'error':'服務尚缺套件：'+', '.join(missing)})
                job_id = secrets.token_urlsafe(24)
                folder = JOBS / job_id
                folder.mkdir()
                (folder / 'input.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
                (folder / 'status.json').write_text('{"stage":"queued"}', encoding='utf-8')
                log = (folder / 'run.log').open('w', encoding='utf-8')
                env = {**os.environ, 'PYTHONIOENCODING':'utf-8', 'PYTHONUNBUFFERED':'1', 'OMP_NUM_THREADS':'4'}
                active = subprocess.Popen([sys.executable, str(ROOT / 'backend' / 'pipeline.py'), str(folder)],
                                          stdout=log, stderr=log, env=env)
                log.close()
                jobs[job_id] = (folder, active, time.time())
            return self.reply(202, {'id':job_id})
        except (ValueError, TypeError, KeyError) as error:
            return self.reply(400, {'error':str(error)})


if __name__ == '__main__':
    if HOST != '127.0.0.1' and not TOKEN:
        raise SystemExit('Public deployment requires TRAINING_TOKEN to protect training resources and uploaded data.')
    print(f'Walmart pipeline: http://{HOST}:{PORT}', flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
