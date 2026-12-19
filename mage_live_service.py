"""Mage-VL 流式事件解说服务：接收 Mac 桥接器推送的切段，逐段门控，事件触发才生成解说。

端点：
  GET  /                查看器页面（画面预览 + 时间线 + 配置 + 手动推送段）
  GET  /health          健康检查
  GET  /events?after=N  增量拉取事件（N = 已见事件数）
  GET|POST /config      热配置（阈值 / token / 帧数 / 段时长 / 提示词）
  POST /upload_segment  multipart file=<切段 mp4>
  GET  /preview/frame   模型最近看到的一帧
  GET  /preview/segment 最近收到的切段
"""
import sys, os, time, json, threading, subprocess, glob
from pathlib import Path

sys.path.insert(0, '/content/Mage/mage_vl')     # 复用官方流式函数 + mamba_ssm 垫片
os.chdir('/content/Mage/mage_vl')

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
import inference_streaming as IS

SERVICE_VERSION = '1.3.0'          # 服务版本号：/health 返回，升级单元据此判断是否最新
MODEL_DIR = '/content/Mage-VL'
SEG_DIR = '/content/live_segments'
CLIP_DIR = Path('/content/live_clips')
PORT = 9070
CONFIG = {
    'gate_threshold': 0.5,
    'max_new_tokens': 96,
    'num_frames': 16,
    'segment_sec': 8,
    'user_prompt': '请用中文描述这段视频中出现的内容和事件，以及任何值得注意的细节。',
}
_CFG_VER = 0
API_KEY = os.environ.get('MAGE_API_KEY', '')    # 走隧道时设置，本地测试留空

os.makedirs(SEG_DIR, exist_ok=True)
os.makedirs(CLIP_DIR, exist_ok=True)
THUMB_DIR = '/content/live_segments/thumbs'
os.makedirs(THUMB_DIR, exist_ok=True)
for old in glob.glob(f'{SEG_DIR}/push_*.mp4'):      # 上次运行积压的旧段不占这次的开头
    os.remove(old)

print('[service] 加载模型...', flush=True)
processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation='sdpa',
).to('cuda').eval()
assert hasattr(model, 'streammind_gate_forward_segments')
print('[service] 模型就绪', flush=True)

EVENTS = []
LOCK = threading.Lock()
STATS = {'segments_processed': 0, 'received': 0}
RECEIVED_AT = {}                   # 段文件路径 -> 送达时刻（事件里带上，页面据此对齐时间轴）
LAST_ERROR = {'text': ''}          # 最近一次处理失败的原因（/health 暴露，方便从隧道直接看）

def process_segment(path, idx, received_at=None):
    """一个切段窗口：码流门控打分，过阈值才 System2 生成。"""
    t0, t1 = idx * CONFIG['segment_sec'], (idx + 1) * CONFIG['segment_sec']
    if CONFIG.get('user_prompt'):
        IS.USER_PROMPT = CONFIG['user_prompt']
    try:
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', '1', '-i', path,
                        '-frames:v', '1', os.path.join(THUMB_DIR, 'latest.jpg')], capture_output=True, timeout=15)
    except Exception:
        pass
    inputs = IS.build_segment_inputs(processor, path, 0.0, float(t1 - t0), 'codec', CLIP_DIR, CONFIG['num_frames'], 2.0)
    if inputs is None:
        return None
    inputs = IS.to_device(inputs, 'cuda', model.dtype)
    visual = IS.gate_inputs(inputs)
    with torch.inference_mode():
        logits = model.streammind_gate_forward_segments([visual])[0]
    p = torch.softmax(logits[-1].float(), dim=-1)[1].item()
    ev = {'idx': len(EVENTS), 't0': round(t0, 1), 't1': round(t1, 1),
          'seg': os.path.basename(path), 'at': round(received_at if received_at else time.time(), 3),
          'p': round(p, 3), 'gate': 'response' if p >= CONFIG['gate_threshold'] else 'silence', 'text': None}
    if p >= CONFIG['gate_threshold']:
        try:
            ev['text'] = IS.generate_current_segment(model, processor, inputs, CONFIG['max_new_tokens'])
        except Exception as exc:
            ev['text'] = f'(生成失败: {exc})'
    with LOCK:
        EVENTS.append(ev)
        STATS['segments_processed'] += 1
    print(f"[live t={t0:.0f}-{t1:.0f}s] gate={ev['gate']} (p={p:.2f})" + (f" -> {ev['text'][:60]}" if ev['text'] else ''), flush=True)
    return ev

# ---------------------------------------------------------------- web
from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

app = FastAPI(title='Mage-VL live streaming gate')
VIEWER = """<!doctype html><html lang="zh" data-zcode-design><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mage-VL 流式解说</title>
<style>
:root{--bg:#0b0d14;--panel:#12151f;--panel2:#171a26;--line:#232838;--ink:#e8e6f0;--dim:#9aa0b5;
--cyan:#7cc4ff;--violet:#b58cff;--ok:#5eead4;--warn:#fbbf24;--r:14px}
*{box-sizing:border-box;margin:0;padding:0}
body{background:radial-gradient(1200px 600px at 70% -10%,#171b2e 0%,var(--bg) 55%);color:var(--ink);
font:14px/1.6 -apple-system,"PingFang SC","Segoe UI",sans-serif;min-height:100vh}
header{position:sticky;top:0;z-index:9;display:flex;align-items:center;justify-content:space-between;
padding:14px 28px;background:rgba(11,13,20,.82);backdrop-filter:blur(14px);border-bottom:1px solid var(--line)}
.brand{display:flex;gap:12px;align-items:center}
.mark{width:34px;height:34px;border-radius:10px;background:#0d0f16;border:2px solid;
border-image:linear-gradient(135deg,var(--cyan),var(--violet)) 1;display:grid;place-items:center}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;border-radius:999px;
background:var(--panel);border:1px solid var(--line);font-size:12px;color:var(--dim)}
.pill b{color:var(--ink);font-weight:600}
.pill .dot{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok);
animation:pulse 2s infinite}
@keyframes pulse{50%{opacity:.4}}
.wrap{max-width:980px;margin:0 auto;padding:24px 28px 80px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px}
.stat .n{font-size:26px;font-weight:700;font-family:ui-monospace,Menlo,monospace}
.stat .n.c1{color:var(--cyan)}.stat .n.c2{color:var(--violet)}.stat .n.c3{color:var(--dim)}
.stat .l{font-size:12px;color:var(--dim);margin-top:2px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:16px 18px;margin-bottom:14px}
.card h2{font-size:13px;font-weight:600;color:var(--dim);letter-spacing:.06em;margin-bottom:12px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
input[type=text]{flex:1;min-width:200px;background:#0e1119;border:1px solid var(--line);color:var(--ink);
padding:10px 14px;border-radius:10px;font-size:13px;outline:0;transition:border-color .2s}
input[type=text]:focus{border-color:var(--cyan)}
button{display:inline-flex;align-items:center;gap:6px;background:#1b2438;color:var(--ink);border:1px solid var(--line);
padding:10px 16px;border-radius:10px;font-size:13px;cursor:pointer;transition:.2s}
button:hover{border-color:var(--cyan);color:var(--cyan)}
button.primary{background:linear-gradient(135deg,#1c3a5e,#2a2154);border-color:#2b4a75}
.chip{font-size:12px;padding:4px 10px;border-radius:999px;border:1px solid var(--line)}
.chip.on{color:var(--ok);border-color:#1e4d47;background:#0d1f1c}
.chip.off{color:var(--dim)}
#feed{display:flex;flex-direction:column;gap:10px}
.ev{display:flex;gap:14px;background:var(--panel2);border:1px solid var(--line);border-radius:var(--r);
padding:14px 16px;animation:in .35s ease}
@keyframes in{from{opacity:0;transform:translateY(-8px)}}
.ev .rail{width:3px;border-radius:3px;background:var(--line);flex:none}
.ev.response .rail{background:linear-gradient(180deg,var(--cyan),var(--violet))}
.ev .body{flex:1;min-width:0}
.ev .meta{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--dim);
font-family:ui-monospace,Menlo,monospace}
.badge{font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px;letter-spacing:.04em}
.ev.response .badge{color:#06121f;background:var(--cyan)}
.ev.silence .badge{color:var(--dim);background:#1d2230}
.bar{flex:1;max-width:180px;height:5px;border-radius:5px;background:#1d2230;overflow:hidden}
.bar i{display:block;height:100%;border-radius:5px}
.ev.response .bar i{background:linear-gradient(90deg,var(--cyan),var(--violet))}
.ev.silence .bar i{background:#3a4157}
.ev .text{margin-top:8px;font-size:14px;color:var(--ink)}
.ev.silence .body{opacity:.6}
.empty{text-align:center;color:var(--dim);padding:40px 0;font-size:13px}
#toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%) translateY(20px);opacity:0;
background:#1b2438;border:1px solid var(--line);color:var(--ink);padding:10px 18px;border-radius:10px;
transition:.3s;pointer-events:none;font-size:13px}
#toast.show{opacity:1;transform:translateX(-50%)}
@media(max-width:720px){.stats{grid-template-columns:repeat(2,1fr)}.wrap{padding:16px}}
</style></head><body>
<header>
 <div class="brand">
  <div class="mark"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="url(#g)" stroke-width="2"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#7cc4ff"/><stop offset="1" stop-color="#b58cff"/></linearGradient></defs><rect x="3" y="8" width="18" height="8" rx="4"/><circle cx="9" cy="12" r="1.6" fill="#7cc4ff" stroke="none"/><circle cx="15" cy="12" r="1.6" fill="#b58cff" stroke="none"/></svg></div>
  <div><h1 style="font-size:17px;font-weight:700">Mage-VL 流式解说</h1>
  <span style="font-size:11px;color:var(--dim)">码流原生 · 事件门控 · System 1 / System 2</span></div>
 </div>
 <div class="pills">
  <span class="pill"><i class="dot"></i><b>实时</b></span>
  <span class="pill">GPU <b>L4 · 23GB</b></span>
  <span class="pill">窗口 <b id="pSeg">0</b></span>
 </div>
</header>
<div class="wrap">
 <section class="stats">
  <div class="stat"><div class="n" id="sProc">0</div><div class="l">已处理窗口</div></div>
  <div class="stat"><div class="n c1" id="sResp">0</div><div class="l">触发解说</div></div>
  <div class="stat"><div class="n c3" id="sSil">0</div><div class="l">静默跳过</div></div>
  <div class="stat"><div class="n c2" id="sAvg">–</div><div class="l">解说平均 p</div></div>
 </section>
 <section class="card">
  <h2>正在解读的画面</h2>
  <div class="row">
   <img id="pvFrame" style="width:46%;border-radius:10px;border:1px solid var(--line);background:#0e1119;min-height:150px">
   <video id="pvSeg" controls autoplay loop muted style="width:52%;border-radius:10px;border:1px solid var(--line);background:#0e1119;min-height:150px"></video>
  </div>
  <div style="font-size:12px;color:var(--dim);margin-top:8px">左：模型此刻看到的帧（2 秒刷新） · 右：最近窗口回放</div>
 </section>
 <section class="card">
  <h2>手动推送段</h2>
  <div class="row">
   <input type="file" id="seg" accept="video/mp4" style="display:none" onchange="pushSeg(this)">
   <button onclick="document.getElementById('seg').click()">选择 mp4 文件</button>
  </div>
 </section>
 <section class="card">
  <h2>模型配置（热生效）</h2>
  <label style="font-size:12px;color:var(--dim)">解说提示词（语言/风格随它走）</label>
  <textarea id="cfgPrompt" rows="3" style="width:100%;background:#0e1119;border:1px solid var(--line);color:var(--ink);
padding:10px;border-radius:10px;font:13px/1.5 inherit;outline:0;resize:vertical;margin:6px 0 12px"></textarea>
  <div class="row">
   <span style="font-size:12px;color:var(--dim)">门控阈值</span>
   <input type="range" id="cfgTh" min="0.1" max="0.9" step="0.05" style="flex:1;accent-color:var(--cyan)">
   <b id="cfgThV" style="font-family:ui-monospace;min-width:36px">0.50</b>
   <span style="font-size:12px;color:var(--dim)">生成 token</span>
   <input type="number" id="cfgTok" style="width:70px;background:#0e1119;border:1px solid var(--line);color:var(--ink);padding:6px;border-radius:8px">
   <span style="font-size:12px;color:var(--dim)">帧数</span>
   <input type="number" id="cfgFr" style="width:60px;background:#0e1119;border:1px solid var(--line);color:var(--ink);padding:6px;border-radius:8px">
   <span style="font-size:12px;color:var(--dim)">段时长(秒)</span>
   <input type="number" id="cfgSeg" min="4" max="30" style="width:60px;background:#0e1119;border:1px solid var(--line);color:var(--ink);padding:6px;border-radius:8px">
   <button class="primary" onclick="saveCfg()">保存配置</button>
   <button onclick="resetCfg()">恢复默认</button>
  </div>
 </section>
 <section class="card" style="padding-bottom:8px">
  <h2>实时时间线</h2>
  <div id="feed"><div class="empty" id="placeholder">推送段后，事件将实时出现在这里</div></div>
 </section>
</div>
<div id="toast"></div>
<script>
const KEY = new URLSearchParams(location.search).get('key') || '';
const api = (p) => p + (p.includes('?') ? '&' : '?') + 'key=' + encodeURIComponent(KEY);
let seen = 0, respN = 0, silN = 0, pSum = 0, lastProc = -1;
const feed = document.getElementById('feed');
function toast(s){ const t = document.getElementById('toast'); t.textContent = s;
  t.classList.add('show'); setTimeout(() => t.classList.remove('show'), 2400); }
async function poll(){
  try {
    const r = await fetch(api('/events?after=' + seen));
    if (r.status === 401) { toast('访问密钥无效'); return; }
    const d = await r.json();
    for (const e of d.events){
      const ph = document.getElementById('placeholder'); if (ph) ph.remove();
      const div = document.createElement('div');
      div.className = 'ev ' + e.gate;
      const pW = Math.round(e.p * 100);
      div.innerHTML = `<div class="rail"></div><div class="body">
        <div class="meta"><span class="badge">${e.gate === 'response' ? '解说' : '静默'}</span>
        <span>[t=${e.t0}s – ${e.t1}s]</span>
        <span>p=${e.p.toFixed(3)}</span>
        <div class="bar"><i style="width:${pW}%"></i></div></div>
        ${e.text ? `<div class="text">${e.text}</div>` : '<div class="text" style="color:var(--dim)">常规内容，跳过生成</div>'}</div>`;
      feed.prepend(div);
      if (e.gate === 'response'){ respN++; pSum += e.p; } else silN++;
      document.getElementById('sResp').textContent = respN;
      document.getElementById('sSil').textContent = silN;
      document.getElementById('sAvg').textContent = respN ? (pSum / respN).toFixed(2) : '–';
    }
    seen = d.processed > 0 ? d.events.length ? d.events[d.events.length - 1].idx + 1 : seen : seen;
    if (d.events.length) seen = d.events[d.events.length - 1].idx + 1;
    document.getElementById('pSeg').textContent = d.processed;
    document.getElementById('sProc').textContent = d.processed;
    if (d.processed > 0){
      document.getElementById('pvFrame').src = api('/preview/frame') + '&t=' + Date.now();
      if (d.processed !== lastProc){ lastProc = d.processed;
        document.getElementById('pvSeg').src = api('/preview/segment') + '&t=' + Date.now(); }
    }
  } catch (e) {}
}
setInterval(poll, 2000); poll();
async function loadCfg(){
  try { const r = await fetch('/config'); const c = (await r.json()).config;
    document.getElementById('cfgPrompt').value = c.user_prompt || '';
    document.getElementById('cfgTh').value = c.gate_threshold;
    document.getElementById('cfgThV').textContent = Number(c.gate_threshold).toFixed(2);
    document.getElementById('cfgTok').value = c.max_new_tokens;
    document.getElementById('cfgFr').value = c.num_frames;
    document.getElementById('cfgSeg').value = c.segment_sec; } catch (e) {}
}
document.getElementById('cfgTh').addEventListener('input', e => {
  document.getElementById('cfgThV').textContent = Number(e.target.value).toFixed(2); });
async function saveCfg(){
  const body = { gate_threshold: Number(document.getElementById('cfgTh').value),
    max_new_tokens: Number(document.getElementById('cfgTok').value),
    num_frames: Number(document.getElementById('cfgFr').value),
    segment_sec: Number(document.getElementById('cfgSeg').value),
    user_prompt: document.getElementById('cfgPrompt').value };
  const r = await fetch('/config', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)});
  toast(r.ok ? '配置已保存，热生效' : '保存失败 ' + r.status); }
async function resetCfg(){
  await fetch('/config', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({gate_threshold: 0.5, max_new_tokens: 96, num_frames: 16, segment_sec: 8,
      user_prompt: '请用中文描述这段视频中出现的内容和事件，以及任何值得注意的细节。'})});
  loadCfg(); toast('已恢复默认'); }
loadCfg();
async function pushSeg(input){
  const f = input.files[0]; if (!f) return;
  const fd = new FormData(); fd.append('file', f);
  const r = await fetch(api('/upload_segment'), {method:'POST', body: fd});
  toast(r.ok ? '已推送段，等待门控判定' : '推送失败 ' + r.status);
  input.value = '';
}
</script></body></html>
"""

@app.get('/')
def home():
    return HTMLResponse(VIEWER)

@app.get('/config')
def get_config():
    with LOCK:
        return {'config': dict(CONFIG), 'ver': _CFG_VER, 'service_version': SERVICE_VERSION}

@app.post('/config')
async def set_config(request: Request):
    global _CFG_VER
    body = await request.json()
    with LOCK:
        for k in ('gate_threshold', 'max_new_tokens', 'num_frames', 'segment_sec'):
            if k in body:
                CONFIG[k] = type(CONFIG[k])(body[k])
        if 'user_prompt' in body:
            CONFIG['user_prompt'] = str(body['user_prompt'])
        _CFG_VER += 1
    return {'ok': True, 'config': dict(CONFIG), 'ver': _CFG_VER}

@app.get('/log')
def service_log(lines: int = 80):
    """服务日志尾部（笔记本把输出写到 /content/live_service.log）。"""
    n = max(1, min(int(lines), 500))
    try:
        with open('/content/live_service.log', 'r', errors='replace') as f:
            tail = f.read().splitlines()[-n:]
    except Exception as exc:
        tail = [f'读取日志失败: {exc}']
    return {'lines': tail, 'last_error': LAST_ERROR['text']}


@app.get('/health')
def health():
    with LOCK:
        return {'status': 'ok', 'version': SERVICE_VERSION, 'events': len(EVENTS),
                'processed': STATS['segments_processed'], 'received': STATS['received'],
                'last_error': LAST_ERROR['text']}

@app.get('/events')
def events(after: int = 0):
    with LOCK:
        return {'events': EVENTS[after:], 'processed': STATS['segments_processed'],
                'version': SERVICE_VERSION}

@app.post('/upload_segment')
async def upload_segment(file: UploadFile):
    """先写临时文件再改名：处理线程只会看到已经写完整的段。"""
    data = await file.read()
    with LOCK:
        STATS['received'] += 1
        path = f'{SEG_DIR}/push_{STATS["received"]:06d}.mp4'
    RECEIVED_AT[path] = time.time()
    tmp = path + '.part'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)
    return {'ok': True, 'queued': path}

def push_watcher():
    """文件大小不再变化即视为写完，立刻处理；积压超过 3 段时跳过最旧的，让解说贴着直播。"""
    processed, sizes, since, done = set(), {}, {}, [0]
    while True:
        try:
            waiting = []
            for f in sorted(glob.glob(f'{SEG_DIR}/push_*.mp4')):
                name = os.path.basename(f)
                if name in processed:
                    continue
                size = os.path.getsize(f)
                if sizes.get(name) != size:
                    sizes[name], since[name] = size, time.time()
                    continue
                if time.time() - since[name] >= 0.6:
                    waiting.append(f)
            for f in waiting[:-3]:
                processed.add(os.path.basename(f))
                print(f'[push] 积压，跳过 {os.path.basename(f)}', flush=True)
            if len(waiting) > 3:
                waiting = waiting[-3:]
            if waiting:
                f = waiting[0]
                processed.add(os.path.basename(f))
                try:
                    ev = process_segment(f, done[0], RECEIVED_AT.pop(f, None))
                    if ev is None:
                        LAST_ERROR['text'] = f'{os.path.basename(f)} 段不可用（build_segment_inputs 返回 None，详见 /log）'
                        print(f'[push] {os.path.basename(f)} 段不可用，跳过', flush=True)
                    else:
                        LAST_ERROR['text'] = ''
                except Exception as exc:
                    import traceback
                    LAST_ERROR['text'] = f'{os.path.basename(f)} 处理出错: {exc!r}'
                    print(f'[push] {os.path.basename(f)} 处理出错: {exc!r}', flush=True)
                    print(traceback.format_exc()[-1200:], flush=True)
                done[0] += 1
            for name in sorted(processed)[:-6]:      # 只留最近 6 段供回放
                try:
                    os.remove(os.path.join(SEG_DIR, name))
                    processed.discard(name)
                except OSError:
                    pass
        except Exception as exc:
            print(f'[push_watcher] {exc}', flush=True)
        time.sleep(0.5)

threading.Thread(target=push_watcher, daemon=True).start()

@app.get('/preview/frame')
def preview_frame():
    f = os.path.join(THUMB_DIR, 'latest.jpg')
    if not os.path.exists(f):
        raise HTTPException(404, 'no frame yet')
    from fastapi.responses import FileResponse
    return FileResponse(f, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

@app.get('/preview/segment')
def preview_segment():
    segs = sorted(glob.glob(f'{SEG_DIR}/push_*.mp4'))
    if not segs:
        raise HTTPException(404, 'no segment yet')
    from fastapi.responses import FileResponse
    return FileResponse(segs[-1], media_type='video/mp4', headers={'Cache-Control': 'no-store'})

uvicorn.run(app, host='0.0.0.0', port=PORT, log_level='warning')
