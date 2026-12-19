#!/usr/bin/env python3
"""Mage 桥接器 v4：本地播放 + 远端分析 + 全参数本地配置。

  播放   —— 本地：ffmpeg 把流源镜像成本地 HLS（hls_live/live.m3u8 + seg_*.ts），浏览器用 hls.js 播放
  分析   —— 远端：按「段时长」切段 → 推送远端 → 门控 + 事件解说
  配置   —— 页面「模型配置」面板：段时长只重启切段器（播放不中断）；其余热推远端 /config

两个 ffmpeg 各自独立：拉流镜像出问题不影响切段推送，切段器改时长不影响播放。
出错时 ffmpeg 的原话直接显示在页面上，不靠猜。

用法：
  python3 mage_bridge.py --port 8093 --colab https://<name>.trycloudflare.com --key <KEY> \
      [--source <直播地址> | --source screen]

浏览器打开 http://127.0.0.1:<port>；运行中可在页面里换源、改配置。
"""
import argparse
import atexit
import glob
import http.server
import json
import os
import signal
import socketserver
import subprocess
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HLS_DIR = os.path.join(HERE, 'hls_live')       # 播放镜像：浏览器从这里取流
SEG_DIR = os.path.join(HERE, 'segments')       # 分析切段：从这里推给远端
LOG_DIR = os.path.join(HERE, 'logs')           # 每个 ffmpeg 一份日志，出错时取原话给页面
PLAYLIST = os.path.join(HLS_DIR, 'live.m3u8')
HLS_TIME = 2                                   # 播放分片时长（秒），越小延迟越低
STALE_LIMIT = 30                               # 这么多秒没有新画面，判定上游卡住
EARLY_FAIL = 10                                # 启动后这么快就退出 = 命令本身有问题
RESTART_BUDGET = 5                             # 两分钟内最多重启这么多次
SCREEN_DEVICE = os.environ.get('MAGE_SCREEN_DEVICE', '3')
COLAB_KEYS = ('gate_threshold', 'max_new_tokens', 'num_frames', 'user_prompt')
DEFAULT_CONFIG = {
    'segment_sec': 8, 'analysis_quality': 'lite', 'gate_threshold': 0.5, 'max_new_tokens': 96,
    'num_frames': 16, 'user_prompt': '请用中文描述这段视频中出现的内容和事件，以及任何值得注意的细节。',
}

STATE = {
    'source': None,
    'remote': '',                  # 远端服务地址（Colab 虚拟机重启后隧道地址会变，页面上可直接改）
    'segment_sec': 8,
    'quality': 'lite',              # 分析画质：lite 省流 / orig 原画
    'stream_id': 0,                 # 播放镜像每（重新）启动一次 +1，页面据此重新挂载播放器
    'stale_limit': STALE_LIMIT,
    'mode': '',                     # 直接转封装 / 转码 / 音频转码
    'mirror': {'starting': False, 'alive': False, 'ready': False, 'stale_sec': None},
    'seg': {'alive': False},
    'push': {'pushed': 0, 'failed': 0, 'error': ''},
    'colab': {'ok': False, 'error': '', 'version': ''},
    'errors': {'mirror': '', 'seg': ''},
    'processed': 0,
    'events': [],
    '_ver': 0,                      # 每次点「接流」+1（重复提交同一地址也重连）
    '_pushed': set(),
    '_push_tries': {},
    '_last_idx': 0,
}
LOCK = threading.RLock()
ARGS = None                        # main() 里赋值：命令行参数


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def explain_remote(status, body):
    """远端返回了非预期内容时，翻译成一句能照着做的话。"""
    if '<!doctype html' in body[:300].lower() or status in ('502', '530'):
        return '隧道不通，Colab 虚拟机已回收或隧道已断——请填笔记本第 6 格打印的新地址'
    if status == '401':
        return '远端要求访问令牌'
    try:
        detail = json.loads(body).get('detail')
        if detail:
            return str(detail)[:120]
    except ValueError:
        pass
    return (f'HTTP {status} ' + body[:80]).strip() if status else '远端没有响应'


def colab_url(path, **params):
    """远端服务地址：自动带上 key，和 path 里已有的查询参数正确拼接。"""
    if ARGS.key:
        params['key'] = ARGS.key
    sep = '&' if '?' in path else '?'
    return f'{ARGS.colab}{path}{sep}{urllib.parse.urlencode(params)}' if params else f'{ARGS.colab}{path}'


# ---------------------------------------------------------------- ffmpeg 进程
class Job:
    """一个 ffmpeg 子进程：独占进程组；停止时先 SIGTERM，2 秒不退就 SIGKILL。"""

    def __init__(self, name):
        self.name = name
        self.proc = None
        self.started = 0.0
        self.early = 0             # 连续「启动即退出」次数
        self.restarts = []         # 最近两分钟内的启动时刻
        self.gave_up = False       # 不再重试（命令有错 / 反复掉线 / 输入播完）
        self.log = os.path.join(LOG_DIR, name + '.log')

    def start(self, cmd):
        self.stop()
        with open(self.log, 'wb') as err:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=err, start_new_session=True)
        self.started = time.time()
        self.restarts = [t for t in self.restarts if self.started - t < 120] + [self.started]

    def alive(self):
        return bool(self.proc) and self.proc.poll() is None

    def stop(self):
        p, self.proc = self.proc, None
        if not p or p.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(2)
                break
            except subprocess.TimeoutExpired:
                pass

    def last_error(self):
        """日志里最后几条报错原话。"""
        try:
            text = open(self.log, 'rb').read().decode('utf-8', 'replace')
        except OSError:
            return ''
        lines = [ln.strip() for ln in text.replace('\r', '\n').splitlines()]
        lines = [ln for ln in lines if ln and not ln.startswith(('frame=', 'size=', 'out#', 'Press [q]'))]
        return ' | '.join(lines[-3:])[-400:]


MIRROR = Job('mirror')             # 给浏览器看的本地 HLS
SEG = Job('seg')                   # 给远端模型看的切段

X264 = ['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-pix_fmt', 'yuv420p', '-g', '50']


def reset_job(job):
    job.early, job.restarts, job.gave_up = 0, [], False


def stop_all():
    MIRROR.stop()
    SEG.stop()


def kill_stray_ffmpeg():
    """清掉上次运行留下的 ffmpeg：桥接器被强杀时子进程会变成孤儿，继续占着输出文件。"""
    out = subprocess.run(['ps', '-axo', 'pid=,command='], capture_output=True, text=True).stdout
    stray = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        exe = parts[1].split(' ', 1)[0]
        if os.path.basename(exe) == 'ffmpeg' and (HLS_DIR in parts[1] or SEG_DIR in parts[1]):
            stray.append(int(parts[0]))
    for pid in stray:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    if stray:
        time.sleep(1.5)
        for pid in stray:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        log(f'已清理上次遗留的 {len(stray)} 个 ffmpeg')


def probe_codecs(source):
    """看一眼源里首条视频、音频的编码；看不出来就按 H.264/AAC 直接转封装。"""
    cmd = ['ffprobe', '-v', 'error']
    if source.startswith('rtsp://'):
        cmd += ['-rtsp_transport', 'tcp']
    cmd += ['-show_entries', 'stream=codec_type,codec_name', '-of', 'json', source]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=25).stdout
        streams = json.loads(out).get('streams', [])
    except Exception as exc:
        log(f'探测编码失败，按直接转封装处理: {str(exc)[:80]}')
        return 'h264', None
    first = {}
    for s in streams:
        first.setdefault(s.get('codec_type'), s.get('codec_name'))
    return first.get('video') or 'h264', first.get('audio')


def build_cmds(source, seg_sec, codecs, quality):
    """返回 (镜像命令, 切段命令, 模式名)。镜像给浏览器看，切段给远端模型看。"""
    if source == 'screen':
        inp = ['-f', 'avfoundation', '-framerate', '30', '-i', f'{SCREEN_DEVICE}:none']
        vcodec, acodec = None, None                 # 屏幕是原始画面，必须编码
    else:
        inp = []
        if source.startswith('rtsp://'):
            inp += ['-rtsp_transport', 'tcp']
        if source.startswith(('http://', 'https://')):
            inp += ['-reconnect', '1', '-reconnect_streamed', '1', '-reconnect_delay_max', '5']
        inp += ['-i', source]
        vcodec, acodec = codecs
    head = ['ffmpeg', '-nostdin', '-loglevel', 'error'] + inp
    # 播放镜像：只要首条视频和音频（字幕、弹幕、数据轨一律丢弃，HLS 封不进非 WebVTT 字幕）；
    # 浏览器只认 H.264，别的编码转码
    venc = [] if vcodec == 'h264' else X264
    aenc = [] if acodec in (None, 'aac', 'mp3') else ['-c:a', 'aac', '-b:a', '128k']
    mirror = (head + ['-map', '0:v:0', '-map', '0:a:0?'] + (venc or ['-c:v', 'copy']) + (aenc or ['-c:a', 'copy'])
              + ['-f', 'hls', '-hls_time', str(HLS_TIME), '-hls_list_size', '6', '-hls_flags', 'delete_segments',
                 '-hls_segment_filename', os.path.join(HLS_DIR, 'seg_%05d.ts'), PLAYLIST])
    # 分析切段：远端模型会把画面缩到 15 万像素再重新编码取特征，所以先缩到 640 宽、去掉声音，
    # 上传体积只剩几十分之一；选「原画」则原样转封装
    if quality == 'orig' and source != 'screen':
        body = ['-map', '0:v:0', '-map', '0:a:0?', '-c', 'copy']
    else:
        body = ['-map', '0:v:0', '-vf', "scale='min(640,iw)':-2", '-c:v', 'libx264', '-preset', 'veryfast',
                '-crf', '23', '-pix_fmt', 'yuv420p', '-an']
    segs = (head + body + ['-f', 'segment', '-segment_time', str(seg_sec), '-reset_timestamps', '1',
                           '-segment_format', 'mp4', os.path.join(SEG_DIR, 'seg_%05d.mp4')])
    mode = '转码' if venc else ('音频转码' if aenc else '直接转封装')
    return mirror, segs, mode


def playlist_age():
    """播放列表距上次更新过了几秒；当前这次镜像还没写出列表时返回 None。"""
    try:
        mtime = os.path.getmtime(PLAYLIST)
    except OSError:
        return None
    return time.time() - mtime if mtime >= MIRROR.started else None


def clear_dir(path, pattern='*'):
    os.makedirs(path, exist_ok=True)
    for f in glob.glob(os.path.join(path, pattern)):
        try:
            os.remove(f)
        except OSError:
            pass


def reset_push():
    with LOCK:
        STATE['_pushed'], STATE['_push_tries'] = set(), {}
        STATE['push'] = {'pushed': 0, 'failed': 0, 'error': ''}


def give_up(job, err_key, msg):
    job.gave_up = True
    job.stop()
    with LOCK:
        STATE['errors'][err_key] = msg
    log(f'{job.name} 停止重试：{msg}')


def supervise(cur):
    """谁掉线重启谁。命令本身有错（启动即退）或反复掉线，就停手并把 ffmpeg 原话交给页面。"""
    for job, key, err in ((MIRROR, 'mcmd', 'mirror'), (SEG, 'scmd', 'seg')):
        if job.gave_up or job.proc is None:
            continue
        if not job.alive():
            if job.proc.returncode == 0:
                job.gave_up = True                       # 输入播完了（点播源），不用重启
                continue
            if time.time() - job.started < EARLY_FAIL:
                job.early += 1
                if job.early >= 3:
                    give_up(job, err, job.last_error() or f'ffmpeg 启动即退出（代码 {job.proc.returncode}）')
                    continue
            if len(job.restarts) >= RESTART_BUDGET:
                give_up(job, err, '两分钟内反复掉线，已停止重连；重新点「接流」可再试')
                continue
            job.start(cur[key])
            if job is MIRROR:
                with LOCK:
                    STATE['stream_id'] += 1
            log(f'{job.name} 掉线，已重启')
        else:
            job.early = 0
    # 拉流进程活着但一直没有新画面 = 上游卡住
    age = playlist_age()
    if MIRROR.alive() and time.time() - MIRROR.started > STALE_LIMIT and (age is None or age > STALE_LIMIT):
        if len(MIRROR.restarts) >= RESTART_BUDGET:
            give_up(MIRROR, 'mirror', f'源持续 {STALE_LIMIT} 秒以上没有新画面，已停止重连')
        else:
            MIRROR.start(cur['mcmd'])
            with LOCK:
                STATE['stream_id'] += 1
            log(f'镜像 {STALE_LIMIT} 秒没有新画面，已重启拉流')


def publish():
    age = playlist_age()
    with LOCK:
        STATE['mirror'].update(alive=MIRROR.alive(), ready=age is not None,
                               stale_sec=int(age) if age is not None else None)
        STATE['seg']['alive'] = SEG.alive()


def source_worker(args):
    """唯一有权启停 ffmpeg 的线程：换源 / 改段时长 / 掉线自愈；其余线程只读状态。"""
    cur = {'ver': None, 'source': None, 'segment_sec': None, 'quality': None,
           'codecs': None, 'mcmd': None, 'scmd': None}
    while True:
        try:
            with LOCK:
                ver, src = STATE['_ver'], STATE['source']
                seg_sec, quality = STATE['segment_sec'], STATE['quality']
            if ver != cur['ver']:
                MIRROR.stop()
                SEG.stop()
                reset_job(MIRROR)
                reset_job(SEG)
                clear_dir(HLS_DIR)
                clear_dir(SEG_DIR, 'seg_*.mp4')
                reset_push()
                cur.update(ver=ver, source=src, segment_sec=seg_sec, quality=quality)
                with LOCK:
                    STATE['stream_id'] += 1
                    STATE['mirror'] = {'starting': bool(src), 'alive': False, 'ready': False, 'stale_sec': None}
                    STATE['seg'] = {'alive': False}
                    STATE['errors'] = {'mirror': '', 'seg': ''}
                    STATE['mode'] = ''
                if not src:
                    log('流源已停')
                else:
                    log(f'接流: {src}')
                    cur['codecs'] = (None, None) if src == 'screen' else probe_codecs(src)
                    cur['mcmd'], cur['scmd'], mode = build_cmds(src, seg_sec, cur['codecs'], quality)
                    with LOCK:
                        STATE['mode'] = mode
                    MIRROR.start(cur['mcmd'])
                    SEG.start(cur['scmd'])
                    with LOCK:
                        STATE['mirror']['starting'] = False
                    log(f'ffmpeg 已启动（{mode}）')
            elif src and (seg_sec, quality) != (cur['segment_sec'], cur['quality']):
                cur['segment_sec'], cur['quality'] = seg_sec, quality
                cur['scmd'] = build_cmds(src, seg_sec, cur['codecs'], quality)[1]
                reset_job(SEG)
                clear_dir(SEG_DIR, 'seg_*.mp4')
                reset_push()
                SEG.start(cur['scmd'])
                log(f'切段设置已变（段时长 {seg_sec}s / 画质 {quality}）：只重启了切段器')
            elif src:
                supervise(cur)
            publish()
        except Exception as exc:
            log('source_worker 异常:', repr(exc))
            with LOCK:
                STATE['mirror']['starting'] = False
        time.sleep(1)


def push_worker(args):
    """把写完的切段推给远端；最后一段要等下一段出现才算写完。"""
    while True:
        try:
            with LOCK:
                active = bool(STATE['source'])
            if active:
                files = sorted(glob.glob(os.path.join(SEG_DIR, 'seg_*.mp4')))
                settled = files if not SEG.alive() else files[:-1]
                for f in settled:
                    try:
                        if time.time() - os.path.getmtime(f) < 1:
                            continue
                    except OSError:
                        continue
                    with LOCK:
                        if f in STATE['_pushed'] or STATE['_push_tries'].get(f, 0) >= 2:
                            continue
                        STATE['_push_tries'][f] = STATE['_push_tries'].get(f, 0) + 1
                    r = subprocess.run(
                        ['curl', '-s', '-m', '90', '--http1.1', '--connect-timeout', '15', '-X', 'POST',
                         '-w', '\n%{http_code}', colab_url('/upload_segment'), '-F', f'file=@{f}'],
                        capture_output=True, text=True)
                    body, _, status = r.stdout.strip().rpartition('\n')
                    status = status.strip()
                    ok = status == '200' and '"ok":true' in body
                    why = (explain_remote(status, body) if r.returncode == 0
                           else f'连不上（curl 退出码 {r.returncode}）')
                    with LOCK:
                        if ok:
                            STATE['_pushed'].add(f)
                            STATE['push'].update(pushed=len(STATE['_pushed']), error='')
                        else:
                            STATE['push']['error'] = why
                            if STATE['_push_tries'].get(f, 0) >= 2:
                                STATE['push']['failed'] += 1
                    log(('已推送: ' if ok else '推送失败: ') +
                        (os.path.basename(f) if ok else STATE['push']['error']))
        except Exception as exc:
            log('push_worker 异常:', repr(exc))
        time.sleep(2)


def events_worker(args):
    """拉远端事件；顺带当作远端连通性探测。"""
    while True:
        try:
            r = subprocess.run(
                ['curl', '-s', '-m', '15', '--http1.1', '--connect-timeout', '10',
                         '-w', '\n%{http_code}', colab_url('/events', after=STATE['_last_idx'])],
                capture_output=True, text=True)
            body, _, status = r.stdout.strip().rpartition('\n')
            if r.returncode != 0:
                raise ValueError(f'连不上（curl 退出码 {r.returncode}）')
            if status.strip() != '200' or not body.lstrip().startswith('{'):
                raise ValueError(explain_remote(status.strip(), body))
            d = json.loads(body)
            fresh = d.get('events')
            if fresh is None:
                raise ValueError('响应里没有 events')
            with LOCK:
                STATE['colab'] = {'ok': True, 'error': '', 'version': d.get('version', '')}
                STATE['processed'] = d.get('processed', STATE['processed'])
                for e in fresh:
                    if not STATE['events'] or e['idx'] > STATE['events'][-1]['idx']:
                        STATE['events'].append(e)
                if fresh:
                    STATE['_last_idx'] = fresh[-1]['idx'] + 1
                del STATE['events'][:-300]
        except Exception as exc:
            with LOCK:
                STATE['colab'] = {'ok': False, 'error': str(exc)[:160], 'version': ''}
        time.sleep(2)


# ---------------------------------------------------------------- 页面
VIEWER = '''<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mage-VL 本地播放 · 远端解说</title>
<style>
:root{--bg:#0b0d14;--panel:#12151f;--panel2:#171a26;--line:#232838;--ink:#e8e6f0;--dim:#9aa0b5;
--cyan:#7cc4ff;--violet:#b58cff;--ok:#5eead4;--warn:#fbbf24;--bad:#ff8095;--r:14px}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font:14px/1.6 -apple-system,"PingFang SC","Segoe UI",sans-serif;min-height:100vh}
header{position:sticky;top:0;z-index:9;display:flex;align-items:center;justify-content:space-between;gap:16px;
padding:12px 28px;background:rgba(11,13,20,.94);border-bottom:1px solid var(--line)}
.brand{display:flex;gap:12px;align-items:center}
.brand h1{font-size:16px;font-weight:700}
.mark{width:30px;height:30px;border-radius:9px;border:1px solid #2b3550;display:grid;place-items:center;flex:none}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{padding:4px 11px;border-radius:999px;background:var(--panel);border:1px solid var(--line);font-size:12px;color:var(--dim);white-space:nowrap}
.pill b{color:var(--ink)}
.wrap{max-width:1080px;margin:0 auto;padding:20px 28px 80px}
.grid{display:grid;grid-template-columns:1.5fr 1fr;gap:16px}
@media(max-width:860px){.grid{grid-template-columns:1fr}.wrap{padding:16px}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:16px 18px;margin-bottom:14px}
.card h2{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:13px;font-weight:600;
color:var(--dim);letter-spacing:.06em;margin-bottom:12px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
input[type=text],input[type=number],textarea{background:#0e1119;border:1px solid var(--line);color:var(--ink);
padding:9px 13px;border-radius:10px;font-size:13px;outline:0;transition:border-color .2s;font-family:inherit}
input[type=text]{flex:1;min-width:200px}
input[type=text]:focus,textarea:focus{border-color:var(--cyan)}
input[type=number]{width:72px;padding:7px}
input[type=range]{accent-color:var(--cyan);flex:1}
textarea{width:100%;resize:vertical}
select{background:#0e1119;border:1px solid var(--line);color:var(--ink);padding:7px 10px;border-radius:10px;font-size:13px;font-family:inherit;outline:0}
button{background:#1b2438;color:var(--ink);border:1px solid var(--line);padding:9px 15px;border-radius:10px;
font-size:13px;cursor:pointer;transition:.2s;white-space:nowrap}
button:hover{border-color:var(--cyan);color:var(--cyan)}
button.primary{background:linear-gradient(135deg,#1c3a5e,#2a2154);border-color:#2b4a75}
video{width:100%;border-radius:12px;background:#0e1119;aspect-ratio:16/9;display:block}
.chip{font-size:12px;padding:3px 10px;border-radius:999px;border:1px solid var(--line);color:var(--dim);white-space:nowrap}
.chip.on{color:var(--ok);border-color:#1e4d47;background:#0d1f1c}
.chip.warn{color:var(--warn);border-color:#5a4a1c;background:#1f1a0c}
.chip.err{color:var(--bad);border-color:#5a2530;background:#1f0d11}
#subtitle{min-height:56px;display:flex;align-items:center;justify-content:center;text-align:center;padding:10px 16px;
margin-top:10px;border-radius:10px;background:rgba(0,0,0,.5);border:1px solid var(--line);font-size:16px;line-height:1.5}
#subtitle:empty::before{content:"等待解说";color:var(--dim);font-size:12px}
.errline{display:none;margin-top:8px;font-size:12px;color:var(--bad);word-break:break-all}
#feed{display:flex;flex-direction:column;gap:10px;max-height:420px;overflow-y:auto}
.ev{display:flex;gap:12px;background:var(--panel2);border:1px solid var(--line);border-radius:var(--r);padding:12px 14px;animation:in .3s ease}
@keyframes in{from{opacity:0;transform:translateY(-6px)}}
.ev .rail{width:3px;border-radius:3px;flex:none;background:var(--line)}
.ev.response .rail{background:linear-gradient(180deg,var(--cyan),var(--violet))}
.ev .body{flex:1;min-width:0}
.ev .meta{display:flex;gap:10px;align-items:center;font-size:12px;color:var(--dim);font-family:ui-monospace,Menlo,monospace}
.badge{font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px}
.ev.response .badge{color:#06121f;background:var(--cyan)}
.ev.silence .badge{color:var(--dim);background:#1d2230}
.bar{flex:1;max-width:160px;height:5px;border-radius:5px;background:#1d2230;overflow:hidden}
.bar i{display:block;height:100%}
.ev.response .bar i{background:linear-gradient(90deg,var(--cyan),var(--violet))}
.ev .text{margin-top:8px;font-size:14px}
.ev.silence .body{opacity:.55}
.empty{text-align:center;color:var(--dim);padding:30px 0;font-size:13px}
label{font-size:12px;color:var(--dim)}
#toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%) translateY(18px);opacity:0;pointer-events:none;
background:#1b2438;border:1px solid var(--line);padding:10px 18px;border-radius:10px;transition:.3s;font-size:13px;z-index:9}
#toast.show{opacity:1;transform:translateX(-50%)}
</style></head><body>
<header>
 <div class="brand">
  <div class="mark"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#7cc4ff" stroke-width="2"><rect x="3" y="8" width="18" height="8" rx="4"/><circle cx="9" cy="12" r="1.6" fill="#7cc4ff" stroke="none"/><circle cx="15" cy="12" r="1.6" fill="#b58cff" stroke="none"/></svg></div>
  <h1>Mage-VL 本地播放 · 远端解说</h1>
 </div>
 <div class="pills">
  <span class="pill">远端 <b id="pColab">—</b></span>
  <span class="pill">已推送 <b id="pPush">0</b></span>
  <span class="pill">解说 <b id="pResp">0</b></span>
 </div>
</header>
<div class="wrap">
 <section class="card">
  <h2>流源</h2>
  <div class="row">
   <input type="text" id="url" placeholder="直播 / 监控流地址（m3u8 / flv / rtsp）">
   <button class="primary" onclick="setSource($('url').value)">接流</button>
   <button onclick="setSource('screen')">屏幕分享</button>
   <span class="chip" id="srcChip">未接流</span>
  </div>
  <div class="row" style="margin-top:10px">
   <label>远端地址</label>
   <input type="text" id="remote" placeholder="Colab 笔记本第 6 格打印的地址">
   <button onclick="setRemote()">连接</button>
  </div>
  <div class="errline" id="remoteError"></div>
 </section>
 <div class="grid">
  <div>
   <section class="card">
    <h2><span>本地播放</span><span class="row" style="flex-wrap:nowrap;gap:6px"><span class="chip" id="modeChip" style="display:none"></span><span class="chip" id="playChip">未接流</span></span></h2>
    <video id="player" controls autoplay muted playsinline></video>
    <div id="subtitle"></div>
    <div class="errline" id="playerError"></div>
   </section>
   <section class="card">
    <h2><span>远端解说时间线</span><span class="chip" id="segChip">未运行</span></h2>
    <div class="errline" id="segError"></div>
    <div id="feed"><div class="empty">接流后，门控触发的解说会出现在这里</div></div>
   </section>
  </div>
  <section class="card">
   <h2>模型配置</h2>
   <div class="row">
    <label>段时长(秒)</label><input type="number" id="cfgSeg" min="4" max="120" value="8">
   </div>
   <div class="row" style="margin-top:10px">
    <label>分析画质</label>
    <select id="cfgQ"><option value="lite">省流（640 宽）</option><option value="orig">原画</option></select>
   </div>
   <div class="row" style="margin-top:10px">
    <label>门控阈值</label><input type="range" id="cfgTh" min="0.1" max="0.9" step="0.05" value="0.5"><b id="cfgThV" style="font-family:ui-monospace">0.50</b>
   </div>
   <div class="row" style="margin-top:10px">
    <label>生成 token</label><input type="number" id="cfgTok" min="16" max="512" value="96">
    <label>帧数</label><input type="number" id="cfgFr" min="4" max="64" value="16">
   </div>
   <label style="display:block;margin:12px 0 6px">解说提示词</label>
   <textarea id="cfgPrompt" rows="4"></textarea>
   <div class="row" style="margin-top:12px">
    <button class="primary" onclick="saveCfg()">保存配置</button>
    <button onclick="resetCfg()">恢复默认</button>
   </div>
  </section>
 </div>
</div>
<div id="toast"></div>
<script src="/hls.js"></script>
<script>
const $ = id => document.getElementById(id);
const DEFAULTS = {segment_sec: 8, analysis_quality: 'lite', gate_threshold: 0.5, max_new_tokens: 96, num_frames: 16,
  user_prompt: '请用中文描述这段视频中出现的内容和事件，以及任何值得注意的细节。'};
function toast(s){ const t = $('toast'); t.textContent = s; t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2800); }

// ---- 播放器：镜像就绪就挂上；镜像重启（stream_id 变化）就重挂
let hls = null, attached = -1, retries = 0, retryStream = -1, lastFatal = '';
function detach(){ if (hls) { hls.destroy(); hls = null; } attached = -1; }
function attach(streamId){
  const video = $('player');
  detach(); attached = streamId;
  if (!(window.Hls && Hls.isSupported())) {        // 原生支持 HLS 的浏览器直接喂地址
    video.src = '/hls/live.m3u8'; video.play().catch(() => {}); return;
  }
  hls = new Hls({ liveSyncDurationCount: 3, liveMaxLatencyDurationCount: 9, maxBufferLength: 12 });
  hls.on(Hls.Events.FRAG_BUFFERED, () => { retries = 0; lastFatal = ''; });
  hls.on(Hls.Events.ERROR, (_, d) => {
    if (!d.fatal) return;
    if (d.type === Hls.ErrorTypes.MEDIA_ERROR) { try { hls.recoverMediaError(); } catch (e) { detach(); } return; }
    lastFatal = d.details; retries++; detach();    // 网络类致命错误：下一轮轮询若流仍就绪会自动重挂
  });
  hls.loadSource('/hls/live.m3u8'); hls.attachMedia(video);
  video.play().catch(() => {});
}

let seen = -1, respN = 0;
function addEvent(e){
  const ph = document.querySelector('.empty'); if (ph) ph.remove();
  const div = document.createElement('div');
  div.className = 'ev ' + e.gate;
  div.innerHTML = '<div class="rail"></div><div class="body">' +
    '<div class="meta"><span class="badge">' + (e.gate === 'response' ? '解说' : '静默') + '</span>' +
    '<span>[t=' + e.t0 + 's – ' + e.t1 + 's]</span><span>p=' + Number(e.p).toFixed(3) + '</span>' +
    '<div class="bar"><i style="width:' + Math.round(e.p * 100) + '%"></i></div></div>' +
    '<div class="text"></div></div>';
  const text = div.querySelector('.text');
  text.textContent = e.text || '常规内容，跳过生成';
  if (!e.text) text.style.color = 'var(--dim)';
  $('feed').prepend(div);
}
function render(s){
  $('pColab').textContent = s.colab.ok ? ('已连接' + (s.colab.version ? ' v' + s.colab.version : '')) : (s.remote ? '未连接' : '未设置');
  if (document.activeElement !== $('remote')) $('remote').value = s.remote;
  $('pColab').style.color = s.colab.ok ? 'var(--ok)' : 'var(--bad)';
  $('pPush').textContent = s.push.failed ? s.push.pushed + ' · 失败 ' + s.push.failed : s.push.pushed;
  const src = $('srcChip');
  src.className = 'chip' + (s.source ? ' on' : '');
  src.textContent = s.source ? (s.source === 'screen' ? '屏幕分享' : '已接流') : '未接流';
  const seg = $('segChip');
  seg.className = 'chip' + (s.seg.alive ? ' on' : (s.errors.seg ? ' err' : ''));
  seg.textContent = s.seg.alive ? '切段中' : (s.errors.seg ? '切段失败' : '未运行');
  const chip = $('playChip'), note = $('playerError');
  let cls = 'chip', text = '未接流', msg = '';
  if (s.source){
    if (s.errors.mirror){ cls += ' err'; text = '拉流失败'; msg = s.errors.mirror; }
    else if (s.mirror.starting || s.mirror.alive){
      if (!s.mirror.ready){ cls += ' on'; text = '正在接流…'; }
      else if (s.mirror.stale_sec > s.stale_limit){ cls += ' warn'; text = '源已 ' + s.mirror.stale_sec + ' 秒无新画面'; }
      else { cls += ' on'; text = '直播中'; }
    } else { text = '播放结束'; }
    if (retries > 10 && attached === -1){ cls = 'chip err'; text = '播放器出错'; msg = lastFatal; }
  }
  chip.className = cls; chip.textContent = text;
  note.textContent = msg; note.style.display = msg ? '' : 'none';
  const mode = $('modeChip');
  mode.textContent = s.mode;
  mode.style.display = s.mode && s.mode !== '直接转封装' ? '' : 'none';
  const lost = !s.colab.ok && s.colab.error;
  $('remoteError').textContent = lost ? '远端连不上：' + s.colab.error : '';
  $('remoteError').style.display = lost ? '' : 'none';
  $('remote').style.borderColor = lost ? 'var(--bad)' : '';
  const pipe = [s.errors.seg && '切段失败：' + s.errors.seg,
    s.colab.ok && s.push.error && '推送失败：' + s.push.error].filter(Boolean).join('；');
  $('segError').textContent = pipe; $('segError').style.display = pipe ? '' : 'none';
}
async function poll(){
  try {
    const s = await (await fetch('/api/state')).json();
    if (s.stream_id !== retryStream){ retryStream = s.stream_id; retries = 0; }
    if (s.mirror.ready && attached !== s.stream_id && retries <= 10) attach(s.stream_id);
    if (!s.mirror.alive && !s.mirror.ready && attached !== -1) detach();
    render(s);
    for (const e of s.events){
      if (e.idx <= seen) continue;
      seen = e.idx; addEvent(e);
      if (e.gate === 'response' && e.text){ respN++; $('subtitle').textContent = e.text; }
    }
    $('pResp').textContent = respN;
  } catch (e) {}
}
async function setSource(v){
  v = (v || '').trim();
  if (!v) return toast('请先填流地址');
  const r = await fetch('/set_source', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({source: v})});
  if (!r.ok) return toast('接流失败 ' + r.status);
  detach(); seen = -1; respN = 0;
  $('feed').innerHTML = '<div class="empty">正在接流…</div>'; $('subtitle').textContent = '';
  toast(v === 'screen' ? '开始屏幕分享' : '正在接流');
}
async function loadCfg(){
  try { const c = await (await fetch('/api/config')).json();
    $('cfgSeg').value = c.segment_sec; $('cfgQ').value = c.analysis_quality || 'lite';
    $('cfgTh').value = c.gate_threshold;
    $('cfgThV').textContent = Number(c.gate_threshold).toFixed(2);
    $('cfgTok').value = c.max_new_tokens; $('cfgFr').value = c.num_frames;
    $('cfgPrompt').value = c.user_prompt || ''; } catch (e) {}
}
$('cfgTh').addEventListener('input', e => { $('cfgThV').textContent = Number(e.target.value).toFixed(2); });
$('url').addEventListener('keydown', e => { if (e.key === 'Enter') setSource($('url').value); });
async function setRemote(){
  let v = $('remote').value.trim();
  while (v.endsWith('/')) v = v.slice(0, -1);
  const r = await fetch('/set_remote', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({remote: v})});
  toast(r.ok ? '远端地址已更新' : '地址不对，要以 http:// 或 https:// 开头');
}
$('remote').addEventListener('keydown', e => { if (e.key === 'Enter') setRemote(); });
async function saveCfg(){
  const body = {segment_sec: Number($('cfgSeg').value), analysis_quality: $('cfgQ').value,
    gate_threshold: Number($('cfgTh').value),
    max_new_tokens: Number($('cfgTok').value), num_frames: Number($('cfgFr').value),
    user_prompt: $('cfgPrompt').value};
  const r = await (await fetch('/api/config', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)})).json();
  toast(r.colab_ok ? (r.seg_changed ? '切段设置已生效，其余参数已推送远端' : '已推送远端')
                   : (r.seg_changed ? '切段设置已生效；远端未连接，其余参数没送达' : '远端未连接，参数没送达'));
}
async function resetCfg(){
  await fetch('/api/config', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(DEFAULTS)});
  loadCfg(); toast('已恢复默认');
}
setInterval(poll, 2000); poll(); loadCfg();
</script></body></html>
'''


# ---------------------------------------------------------------- HTTP 服务
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype='text/html; charset=utf-8'):
        body_b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body_b)))
        self.end_headers()
        self.wfile.write(body_b)

    def _serve(self, path, ctype):
        try:
            with open(path, 'rb') as f:
                self._send(200, f.read(), ctype)
        except OSError:
            self._send(404, '{"error":"not ready"}', 'application/json')

    def _colab(self, path, body=None):
        """访问远端服务。返回 (是否成功, 响应字典)。"""
        url = colab_url(path, **body) if body else colab_url(path)
        try:
            req = urllib.request.Request(url, method='POST' if body is not None else 'GET',
                                         data=json.dumps(body).encode() if body is not None else None,
                                         headers={'Content-Type': 'application/json'})
            return True, json.loads(urllib.request.urlopen(req, timeout=15).read())
        except Exception as exc:
            return False, {'error': str(exc)[:120]}

    def do_GET(self):
        route = urllib.parse.urlparse(self.path).path
        if route == '/':
            self._send(200, VIEWER)
        elif route == '/hls.js':
            self._serve(os.path.join(HERE, 'hls.light.min.js'), 'application/javascript; charset=utf-8')
        elif route.startswith('/hls/'):
            name = os.path.basename(urllib.parse.unquote(route))
            ctype = {'.m3u8': 'application/vnd.apple.mpegurl', '.ts': 'video/mp2t'}.get(os.path.splitext(name)[1])
            if ctype:
                self._serve(os.path.join(HLS_DIR, name), ctype)
            else:
                self._send(404, '{"error":"not found"}', 'application/json')
        elif route == '/api/state':
            with LOCK:
                self._send(200, json.dumps({k: v for k, v in STATE.items() if not k.startswith('_')},
                                           ensure_ascii=False), 'application/json; charset=utf-8')
        elif route == '/api/config':
            with LOCK:
                merged = dict(DEFAULT_CONFIG, segment_sec=STATE['segment_sec'])
            ok, col = self._colab('/config')
            if ok:
                merged.update(col.get('config', {}))
                merged.update(segment_sec=STATE['segment_sec'], analysis_quality=STATE['quality'])
            merged['colab_ok'] = ok
            self._send(200, json.dumps(merged, ensure_ascii=False), 'application/json; charset=utf-8')
        else:
            self._send(404, '{"error":"not found"}', 'application/json')

    def do_POST(self):
        route = urllib.parse.urlparse(self.path).path
        length = int(self.headers.get('Content-Length', 0))
        try:
            body = json.loads(self.rfile.read(length) or b'{}')
        except Exception:
            body = {}
        if route == '/set_source':
            with LOCK:
                STATE['source'] = (body.get('source') or '').strip() or None
                STATE['_ver'] += 1
                STATE['events'] = []
            self._send(200, '{"ok":true}', 'application/json')
        elif route == '/set_remote':
            remote = (body.get('remote') or '').strip().rstrip('/')
            parsed = urllib.parse.urlparse(remote)
            if parsed.scheme not in ('http', 'https') or not parsed.netloc:
                self._send(400, '{"error":"invalid"}', 'application/json')
            else:
                with LOCK:
                    ARGS.colab = remote
                    STATE['remote'] = remote
                    STATE['colab'] = {'ok': False, 'error': ''}
                log(f'远端地址改为: {remote}')
                self._send(200, '{"ok":true}', 'application/json')
        elif route == '/api/config':
            with LOCK:
                seg_sec = max(4, min(120, int(body.get('segment_sec') or STATE['segment_sec'])))
                quality = body.get('analysis_quality')
                if quality not in ('lite', 'orig'):
                    quality = STATE['quality']
                changed = (seg_sec, quality) != (STATE['segment_sec'], STATE['quality'])
                STATE['segment_sec'], STATE['quality'] = seg_sec, quality
            col_body = {k: body[k] for k in COLAB_KEYS if k in body}
            ok, resp = self._colab('/config', col_body) if col_body else (True, {})
            self._send(200, json.dumps({'segment_sec': seg_sec, 'analysis_quality': quality,
                                        'seg_changed': changed, 'colab_ok': ok,
                                        'colab_error': None if ok else resp.get('error')},
                                       ensure_ascii=False), 'application/json; charset=utf-8')
        else:
            self._send(404, '{"error":"not found"}', 'application/json')


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8093)
    ap.add_argument('--colab', required=True, help='远端服务地址（cloudflared 隧道）')
    ap.add_argument('--key', default='', help='远端服务访问令牌')
    ap.add_argument('--source', default='', help='初始流源：直播地址 或 screen')
    args = ap.parse_args()
    args.colab = args.colab.rstrip('/')
    global ARGS
    ARGS = args
    STATE['remote'] = args.colab

    os.makedirs(LOG_DIR, exist_ok=True)
    kill_stray_ffmpeg()
    clear_dir(HLS_DIR)
    clear_dir(SEG_DIR, 'seg_*.mp4')
    signal.signal(signal.SIGTERM, lambda *_: (stop_all(), os._exit(0)))
    atexit.register(stop_all)
    if args.source:
        STATE['source'] = args.source
        STATE['_ver'] = 1

    threading.Thread(target=source_worker, args=(args,), daemon=True).start()
    threading.Thread(target=push_worker, args=(args,), daemon=True).start()
    threading.Thread(target=events_worker, args=(args,), daemon=True).start()

    server = Server(('127.0.0.1', args.port), Handler)
    log(f'桥接器 v4 就绪: http://127.0.0.1:{args.port}  |  远端: {args.colab}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
