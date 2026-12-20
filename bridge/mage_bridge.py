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
THUMB_DIR = os.path.join(HERE, 'thumbs')       # 解说片段缩略图缓存（按需生成）
MAPPING_FILE = os.path.join(HERE, 'mapping.json')  # 远端段名 -> 本地切段文件（重启后仍能对上）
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
    '_mapping': {},                 # 远端段名（push_000001.mp4）-> {'local': 本地段文件名, 'at': 推送时刻}
    '_ver': 0,                      # 每次点「接流」+1（重复提交同一地址也重连）
    '_pushed': set(),
    '_push_tries': {},
    '_last_idx': None,              # None = 首次轮询对齐远端当前进度，不导入历史
}
LOCK = threading.RLock()
ARGS = None                        # main() 里赋值：命令行参数


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def save_mapping():
    items = sorted(STATE['_mapping'].items(), key=lambda kv: kv[1].get('at', 0))[-500:]
    STATE['_mapping'] = dict(items)
    try:
        tmp = MAPPING_FILE + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(STATE['_mapping'], f)
        os.replace(tmp, MAPPING_FILE)
    except OSError as exc:
        log('保存段映射失败:', exc)


def load_mapping():
    try:
        with open(MAPPING_FILE) as f:
            d = json.load(f)
        if isinstance(d, dict):
            STATE['_mapping'] = d
    except (OSError, ValueError):
        pass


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


KEEP_SEGMENTS = 200                 # 本地只留最近这么多段，供解说回看


def prune_old_segments():
    """删掉太旧的切段与缩略图，并清掉指向已删文件的映射。"""
    try:
        segs = sorted(glob.glob(os.path.join(SEG_DIR, 'seg_*.mp4')))
        old = segs[:-KEEP_SEGMENTS] if len(segs) > KEEP_SEGMENTS else []
        removed = set()
        for f in old:
            try:
                os.remove(f)
            except OSError:
                continue
            removed.add(os.path.basename(f))
            try:
                os.remove(os.path.join(THUMB_DIR, os.path.splitext(os.path.basename(f))[0] + '.jpg'))
            except OSError:
                pass
        if removed:
            for k in [k for k, v in STATE['_mapping'].items() if v.get('local') in removed]:
                STATE['_mapping'].pop(k, None)
            save_mapping()
    except Exception as exc:
        log('清理旧段失败:', exc)


def push_worker(args):
    """把写完的切段推给远端；最后一段要等下一段出现才算写完。"""
    while True:
        try:
            with LOCK:
                active = bool(STATE['source']) and STATE['colab'].get('ok', False)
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
                            try:
                                queued = os.path.basename(json.loads(body).get('queued') or '')
                            except ValueError:
                                queued = ''
                            if queued:
                                STATE['_mapping'][queued] = {'local': os.path.basename(f),
                                                             'at': round(time.time(), 3)}
                                save_mapping()
                        else:
                            STATE['push']['error'] = why
                            if STATE['_push_tries'].get(f, 0) >= 2:
                                STATE['push']['failed'] += 1
                    log(('已推送: ' if ok else '推送失败: ') +
                        (os.path.basename(f) if ok else STATE['push']['error']))
            prune_old_segments()
        except Exception as exc:
            log('push_worker 异常:', repr(exc))
        time.sleep(2)


def events_worker(args):
    """拉远端事件；顺带当作远端连通性探测。"""
    while True:
        try:
            r = subprocess.run(
                ['curl', '-s', '-m', '15', '--http1.1', '--connect-timeout', '10',
                         '-w', '\n%{http_code}', colab_url('/events', after=STATE['_last_idx'] or 0)],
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
                processed = d.get('processed', 0)
                if STATE['_last_idx'] is None:
                    STATE['_last_idx'] = processed          # 首次对齐：只从这之后开始收事件
                    STATE['processed'] = processed
                    STATE['colab'] = {'ok': True, 'error': '', 'version': d.get('version', '')}
                    time.sleep(2)
                    continue
                if processed < STATE['_last_idx']:          # 远端服务重启，编号从 0 重新开始
                    STATE['events'] = []
                    STATE['_last_idx'] = 0
                    log(f'远端事件编号归零（processed={processed}），重新从 0 接收')
                STATE['colab'] = {'ok': True, 'error': '', 'version': d.get('version', '')}
                STATE['processed'] = processed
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
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mage-VL 流式解说</title>
<style>
:root{--bg:#0a0a0c;--panel:#111113;--panel2:#16161a;--line:#232329;--line2:#34302a;--ink:#f1ede4;--dim:#8d887e;
--gold:#c8a25a;--gold2:#e6cf9f;--bad:#e07a7a;--r:12px}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{background:var(--bg);color:var(--ink);font:14px/1.6 -apple-system,"PingFang SC","Segoe UI",sans-serif}
.serif{font-family:"Georgia","Times New Roman",ui-serif,serif;font-variant-numeric:tabular-nums}
header{height:58px;display:flex;align-items:center;justify-content:space-between;gap:16px;padding:0 28px;
border-bottom:1px solid var(--line);background:var(--bg);position:sticky;top:0;z-index:20}
.brand{display:flex;gap:11px;align-items:center}
.brand h1{font-size:15px;font-weight:600;letter-spacing:.02em}
.brand .sub{font-size:11px;color:var(--dim);letter-spacing:.08em}
.mark{width:28px;height:28px;border-radius:7px;border:1px solid var(--gold);display:grid;place-items:center;flex:none}
nav.tabs{display:flex;gap:26px;height:100%}
nav.tabs button{background:none;border:none;color:var(--dim);font-size:13px;letter-spacing:.06em;height:100%;
padding:0 2px;cursor:pointer;position:relative;font-family:inherit}
nav.tabs button:hover{color:var(--ink)}
nav.tabs button.active{color:var(--ink)}
nav.tabs button.active::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:2px;background:var(--gold)}
.hpills{display:flex;gap:8px;align-items:center}
.hpill{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--dim);padding:3px 10px;
border:1px solid var(--line);border-radius:999px;white-space:nowrap}
.hpill b{color:var(--ink);font-weight:500}
.dot{width:6px;height:6px;border-radius:50%;background:var(--gold);display:inline-block}
.dot.off{background:#4a463f}.dot.err{background:var(--bad)}
.wrap{max-width:1280px;margin:0 auto;padding:22px 28px 60px}
.tabpane{display:none}.tabpane.active{display:block}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:16px 18px;margin-bottom:16px}
.card h2{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:12px;font-weight:500;
color:var(--dim);letter-spacing:.1em;margin-bottom:12px}
.card h2 .row{flex-wrap:nowrap;gap:6px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
input[type=text],input[type=number],textarea{background:#0c0c0e;border:1px solid var(--line);color:var(--ink);
padding:8px 12px;border-radius:8px;font-size:13px;outline:0;font-family:inherit;transition:border-color .15s}
input[type=text]{flex:1;min-width:200px}
input[type=text]:focus,textarea:focus{border-color:var(--gold)}
input[type=number]{width:72px;padding:6px 8px}
input[type=range]{accent-color:var(--gold);flex:1;min-width:120px}
textarea{width:100%;resize:vertical}
select{background:#0c0c0e;border:1px solid var(--line);color:var(--ink);padding:6px 9px;border-radius:8px;font-size:13px;font-family:inherit;outline:0}
button{background:#1a1a1e;color:var(--ink);border:1px solid var(--line);padding:8px 14px;border-radius:8px;
font-size:13px;cursor:pointer;transition:border-color .15s,color .15s;white-space:nowrap;font-family:inherit}
button:hover{border-color:var(--gold);color:var(--gold2)}
button.primary{background:var(--gold);border-color:var(--gold);color:#15120c;font-weight:600}
button.primary:hover{background:var(--gold2);border-color:var(--gold2);color:#15120c}
video{width:100%;border-radius:10px;background:#000;aspect-ratio:16/9;display:block}
.chip{font-size:11px;padding:2px 9px;border-radius:999px;border:1px solid var(--line);color:var(--dim);white-space:nowrap}
.chip.on{color:var(--gold2);border-color:var(--line2)}
.chip.warn{color:#d9b36a;border-color:#4a3d24}
.chip.err{color:var(--bad);border-color:#4a2626}
label{font-size:12px;color:var(--dim)}
.empty{color:var(--dim);font-size:13px}
.errline{display:none;margin-top:8px;font-size:12px;color:var(--bad);word-break:break-all}
#toast{position:fixed;left:50%;bottom:26px;transform:translateX(-50%) translateY(16px);opacity:0;pointer-events:none;
background:#1a1a1e;border:1px solid var(--line2);padding:9px 17px;border-radius:8px;transition:.25s;font-size:13px;z-index:30}
#toast.show{opacity:1;transform:translateX(-50%)}
.banner{display:none;margin-bottom:16px;padding:9px 14px;border:1px solid #4a2626;border-radius:8px;background:#160e0e;
color:#e0a0a0;font-size:12.5px;cursor:pointer}
.banner.show{display:block}
/* 直播页 */
.live-grid{display:grid;grid-template-columns:1.55fr 1fr;gap:16px;align-items:start}
@media(max-width:940px){.live-grid{grid-template-columns:1fr}}
.review-meta{font-size:11.5px;color:var(--dim);font-family:ui-monospace,Menlo,monospace}
.review-text{font-size:15px;line-height:1.75;min-height:70px;white-space:pre-wrap}
.review-text.empty{color:var(--dim);font-size:13px}
.ph{display:flex;align-items:center;justify-content:center;min-height:170px;border:1px dashed var(--line);border-radius:10px;
color:var(--dim);font-size:12.5px;text-align:center;padding:14px}
/* 事件分析页 */
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.stat{border:1px solid var(--line);border-radius:10px;padding:10px 14px;background:var(--panel2)}
.stat .n{font-size:24px;font-weight:500;line-height:1.25}
.stat .l{font-size:11px;color:var(--dim);letter-spacing:.08em;margin-top:1px}
.stat.gold .n{color:var(--gold2)}
.chartwrap{background:#0c0c0e;border:1px solid var(--line);border-radius:10px;padding:8px 8px 2px}
#chart{width:100%;height:130px;display:block;cursor:pointer}
.chartmeta{display:flex;justify-content:space-between;font-size:11px;color:var(--dim);padding:4px 4px 4px;font-family:ui-monospace,Menlo,monospace}
.bar-r{fill:var(--gold);cursor:pointer}.bar-r:hover{fill:var(--gold2)}
.bar-s{fill:#2a2a31;cursor:pointer}.bar-s:hover{fill:#3a3a44}
.bar-sel{stroke:#f1ede4;stroke-width:1.4}
.thr{stroke:#7a6842;stroke-width:1;stroke-dasharray:4 3}
.thr-t{fill:#9a8558;font-size:9px;font-family:ui-monospace,Menlo,monospace}
.ev-grid{display:grid;grid-template-columns:1fr 1.15fr;gap:16px;align-items:start}
@media(max-width:940px){.ev-grid{grid-template-columns:1fr}}
#timeline{display:flex;flex-direction:column;gap:4px;max-height:560px;overflow-y:auto;padding-right:4px}
.item{display:flex;gap:10px;padding:7px 8px;border-radius:8px;border:1px solid transparent;cursor:pointer;align-items:center;transition:background .12s}
.item:hover{background:var(--panel2)}
.item.active{border-color:var(--line2);background:var(--panel2)}
.item.silence{opacity:.55}
.item .thumb{width:86px;height:48px;border-radius:5px;object-fit:cover;background:#000;flex:none;display:block}
.item .thumb.none{display:grid;place-items:center;color:var(--dim);font-size:10px;border:1px dashed var(--line)}
.item .thumb.none::after{content:"无片段"}
.item .ibody{flex:1;min-width:0}
.item .imeta{display:flex;gap:8px;align-items:center;font-size:11px;color:var(--dim);font-family:ui-monospace,Menlo,monospace}
.item .itext{font-size:12.5px;color:var(--ink);overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;margin-top:1px}
.item.silence .itext{color:var(--dim)}
.badge{font-size:10px;font-weight:600;padding:1px 7px;border-radius:999px;letter-spacing:.04em}
.badge.response{color:#15120c;background:var(--gold)}
.badge.silence{color:var(--dim);border:1px solid var(--line)}
.follow{display:flex;align-items:center;gap:5px;font-size:12px;color:var(--dim);cursor:pointer;user-select:none;letter-spacing:0}
/* 设置页 */
.set-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;align-items:start}
@media(max-width:940px){.set-grid{grid-template-columns:1fr}}
.cfggrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 18px}
.cfggrid .field{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.cfggrid .span2{grid-column:1/-1}
.kv{display:flex;justify-content:space-between;font-size:12px;color:var(--dim);padding:5px 0;border-bottom:1px solid var(--line)}
.kv b{color:var(--ink);font-weight:500;font-family:ui-monospace,Menlo,monospace}
</style></head><body>
<header>
 <div class="brand">
  <div class="mark"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#c8a25a" stroke-width="1.8"><rect x="3" y="8" width="18" height="8" rx="4"/><circle cx="9" cy="12" r="1.5" fill="#c8a25a" stroke="none"/><circle cx="15" cy="12" r="1.5" fill="#c8a25a" stroke="none"/></svg></div>
  <div><h1>Mage-VL 流式解说</h1><div class="sub">本机播放 · 远端分析</div></div>
 </div>
 <nav class="tabs">
  <button class="tab active" data-tab="live" onclick="showTab('live')">直播</button>
  <button class="tab" data-tab="events" onclick="showTab('events')">事件分析</button>
  <button class="tab" data-tab="setup" onclick="showTab('setup')">设置</button>
 </nav>
 <div class="hpills">
  <span class="hpill"><i class="dot" id="liveDot"></i><b id="pLive">未接流</b></span>
  <span class="hpill">远端 <b id="pColab">—</b></span>
 </div>
</header>
<div class="wrap">
 <div class="banner" id="banner" onclick="showTab('setup')"></div>

 <!-- 直播 -->
 <section class="tabpane active" id="pane-live">
  <div class="live-grid">
   <section class="card" style="margin:0">
    <h2><span>直播画面</span><span class="row"><span class="chip" id="modeChip" style="display:none"></span><span class="chip" id="playChip">未接流</span></span></h2>
    <video id="player" controls autoplay muted playsinline></video>
    <div class="errline" id="playerError"></div>
   </section>
   <section class="card" style="margin:0">
    <h2><span>最新解说</span><span class="review-meta" id="liveMeta"></span></h2>
    <video id="liveClip" controls muted playsinline loop style="display:none"></video>
    <div class="ph" id="liveEmpty">等待解说事件</div>
    <div class="review-text empty" id="liveText" style="margin-top:12px">接收流源后，这里显示最近一条解说及其对应画面</div>
   </section>
  </div>
 </section>

 <!-- 事件分析 -->
 <section class="tabpane" id="pane-events">
  <div class="stats">
   <div class="stat"><div class="n serif" id="stTotal">0</div><div class="l">已处理段</div></div>
   <div class="stat gold"><div class="n serif" id="stResp">0</div><div class="l">解说</div></div>
   <div class="stat"><div class="n serif" id="stSil">0</div><div class="l">静默</div></div>
   <div class="stat"><div class="n serif" id="stAvg">–</div><div class="l">平均门控概率</div></div>
  </div>
  <section class="card">
   <h2><span>门控概率</span><span class="row"><span class="chip" id="segChip">未运行</span></span></h2>
   <div class="chartwrap">
    <svg id="chart" viewBox="0 0 600 110" preserveAspectRatio="none"></svg>
   </div>
   <div class="chartmeta"><span id="chartHint">最近 60 段的门控概率（点击柱形查看该段）</span><span id="chartThr"></span></div>
   <div class="errline" id="segError"></div>
  </section>
  <div class="ev-grid">
   <section class="card" style="margin:0">
    <h2><span>事件时间轴</span><span class="row"><select id="evFilter" onchange="applyFilter()" style="padding:3px 8px;font-size:12px"><option value="all">全部</option><option value="response">仅解说</option><option value="silence">仅静默</option></select><label class="follow"><input type="checkbox" id="followChk" checked onchange="setFollow(this.checked)">跟随最新</label></span></h2>
    <div id="timeline"><div class="empty">暂无事件</div></div>
   </section>
   <section class="card" style="margin:0">
    <h2><span>事件详情</span><span class="review-meta" id="evMeta"></span></h2>
    <video id="evClip" controls muted playsinline loop style="display:none"></video>
    <div class="ph" id="evEmpty">在左侧时间轴选择一条事件</div>
    <div class="review-text empty" id="evText" style="margin-top:12px">这里显示该事件对应的画面与解说</div>
   </section>
  </div>
 </section>

 <!-- 设置 -->
 <section class="tabpane" id="pane-setup">
  <div class="banner" id="remoteError" style="cursor:default"></div>
  <div class="set-grid">
   <section class="card" style="margin:0">
    <h2><span>流源</span><span class="chip" id="srcChip">未接流</span></h2>
    <div class="row">
     <input type="text" id="url" placeholder="直播 / 监控流地址（m3u8 / flv / rtsp）">
    </div>
    <div class="row" style="margin-top:10px">
     <button class="primary" onclick="setSource($('url').value)">接流</button>
     <button onclick="setSource('screen')">屏幕分享</button>
    </div>
    <h2 style="margin-top:18px"><span>远端服务</span></h2>
    <div class="row">
     <input type="text" id="remote" placeholder="Colab 笔记本第 6 格打印的地址">
     <button onclick="setRemote()">连接</button>
    </div>
    <div class="kv" style="margin-top:10px"><span>远端状态</span><b id="kvColab">—</b></div>
    <div class="kv"><span>推送</span><b id="kvPush">0</b></div>
    <div class="kv" style="border-bottom:none"><span>本机模式</span><b id="kvMode">—</b></div>
   </section>
   <section class="card" style="margin:0">
    <h2><span>模型配置</span></h2>
    <div class="cfggrid">
     <div class="field"><label>段时长（秒）</label><input type="number" id="cfgSeg" min="4" max="120" value="8"></div>
     <div class="field"><label>分析画质</label><select id="cfgQ"><option value="lite">省流（640 宽）</option><option value="orig">原画</option></select></div>
     <div class="field"><label>生成 token</label><input type="number" id="cfgTok" min="16" max="512" value="96"></div>
     <div class="field"><label>帧数</label><input type="number" id="cfgFr" min="4" max="64" value="16"></div>
     <div class="field span2"><label style="white-space:nowrap">门控阈值</label><input type="range" id="cfgTh" min="0.1" max="0.9" step="0.05" value="0.5"><b class="serif" id="cfgThV" style="min-width:32px">0.50</b></div>
     <div class="field span2"><label style="white-space:nowrap">解说提示词</label></div>
     <div class="field span2"><textarea id="cfgPrompt" rows="3"></textarea></div>
     <div class="field span2" style="gap:10px"><button class="primary" onclick="saveCfg()">保存配置</button><button onclick="resetCfg()">恢复默认</button></div>
    </div>
   </section>
  </div>
 </section>
</div>
<div id="toast"></div>
<script src="/hls.js"></script>
<script>
const $ = id => document.getElementById(id);
const DEFAULTS = {segment_sec: 8, analysis_quality: 'lite', gate_threshold: 0.5, max_new_tokens: 96, num_frames: 16,
  user_prompt: '请用中文描述这段视频中出现的内容和事件，以及任何值得注意的细节。'};
let THRESHOLD = 0.5;
function toast(s){ const t = $('toast'); t.textContent = s; t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2400); }
function showTab(name){
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tabpane').forEach(p => p.classList.toggle('active', p.id === 'pane-' + name));
  try { localStorage.setItem('mageTab', name); } catch (e) {}
  if (name === 'events') requestAnimationFrame(renderChart);
}
function fmtTime(at){
  if(!at) return '--:--';
  const d = new Date(at * 1000), p = n => String(n).padStart(2, '0');
  return p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
}

// ---- 直播播放器
let hls = null, attached = -1, retries = 0, retryStream = -1, lastFatal = '';
function detach(){ if (hls) { hls.destroy(); hls = null; } attached = -1; }
function attach(streamId){
  const video = $('player');
  detach(); attached = streamId;
  if (!(window.Hls && Hls.isSupported())) { video.src = '/hls/live.m3u8'; video.play().catch(() => {}); return; }
  hls = new Hls({ liveSyncDurationCount: 3, liveMaxLatencyDurationCount: 9, maxBufferLength: 12 });
  hls.on(Hls.Events.FRAG_BUFFERED, () => { retries = 0; lastFatal = ''; });
  hls.on(Hls.Events.ERROR, (_, d) => {
    if (!d.fatal) return;
    if (d.type === Hls.ErrorTypes.MEDIA_ERROR) { try { hls.recoverMediaError(); } catch (e) { detach(); } return; }
    lastFatal = d.details; retries++; detach();
  });
  hls.loadSource('/hls/live.m3u8'); hls.attachMedia(video);
  video.play().catch(() => {});
}

// ---- 数据
let events = [], follow = true, selectedIdx = null, renderedMax = -1, itemEls = new Map();
let lastLiveResp = -1;

function setFollow(v){
  follow = v; $('followChk').checked = v;
  if (v && events.length) selectEvent(events[events.length - 1].idx);
}

function fillReview(e, video, empty, text, meta, prefix){
  meta.textContent = e ? (fmtTime(e.at) + ' · 第 ' + (e.idx + 1) + ' 段 · p=' + Number(e.p).toFixed(3)) : '';
  if (!e){
    video.style.display = 'none'; video.removeAttribute('src'); delete video.dataset.idx;
    empty.style.display = 'flex'; text.textContent = ''; text.classList.add('empty'); return;
  }
  if (e.clip){
    if (video.dataset.idx !== String(e.idx)){
      video.dataset.idx = String(e.idx);
      video.src = '/clips/' + e.clip + '?t=' + (e.at || e.idx);
      if (e.thumb) video.poster = '/thumbs/' + e.thumb; else video.removeAttribute('poster');
      video.play().catch(() => {});
    }
    video.style.display = 'block'; empty.style.display = 'none';
  } else {
    video.style.display = 'none'; video.removeAttribute('src'); delete video.dataset.idx;
    empty.textContent = '这条事件没有对应画面（远端旧版本，或该段早于桥接器重启）';
    empty.style.display = 'flex';
  }
  if (e.text){ text.textContent = e.text; text.classList.remove('empty'); }
  else { text.textContent = '常规内容，门控未触发解说（p=' + Number(e.p).toFixed(2) + ' < ' + THRESHOLD + '）'; text.classList.add('empty'); }
}

$('evClip').onerror = () => {
  $('evClip').style.display = 'none';
  $('evEmpty').textContent = '该段片段文件不存在（可能已被清理）';
  $('evEmpty').style.display = 'flex';
};
$('liveClip').onerror = () => {
  $('liveClip').style.display = 'none';
  $('liveEmpty').textContent = '该段片段文件不存在（可能已被清理）';
  $('liveEmpty').style.display = 'flex';
};

function makeItem(e){
  const div = document.createElement('div');
  div.className = 'item ' + e.gate + (selectedIdx === e.idx ? ' active' : '');
  div.dataset.idx = e.idx; div.dataset.gate = e.gate;
  const thumb = e.thumb ? '<img class="thumb" loading="lazy" src="/thumbs/' + e.thumb + '">' : '<div class="thumb none"></div>';
  div.innerHTML = thumb +
    '<div class="ibody"><div class="imeta"><span class="badge ' + e.gate + '">' + (e.gate === 'response' ? '解说' : '静默') + '</span>' +
    '<span>' + fmtTime(e.at) + '</span><span>#' + (e.idx + 1) + '</span>' +
    '<span>p=' + Number(e.p).toFixed(2) + '</span></div>' +
    '<div class="itext"></div></div>';
  div.querySelector('.itext').textContent = e.text || '常规内容，未生成解说';
  const img = div.querySelector('img.thumb');
  if (img) img.onerror = () => { const ph = document.createElement('div'); ph.className = 'thumb none'; img.replaceWith(ph); };
  div.onclick = () => { setFollow(false); selectEvent(e.idx); };
  return div;
}

function applyFilter(){
  const f = $('evFilter').value;
  document.querySelectorAll('#timeline .item').forEach(el => {
    el.style.display = (f === 'all' || el.dataset.gate === f) ? '' : 'none';
  });
}

function updateTimeline(){
  const tl = $('timeline');
  const filt = $('evFilter').value;
  for (const e of events){
    if (e.idx <= renderedMax) continue;
    const ph = tl.querySelector('.empty'); if (ph) ph.remove();
    const el = makeItem(e);
    if (filt !== 'all' && e.gate !== filt) el.style.display = 'none';
    tl.prepend(el);
    itemEls.set(e.idx, el);
    renderedMax = Math.max(renderedMax, e.idx);
  }
  while (tl.children.length > 200) { const last = tl.lastElementChild; tl.removeChild(last); itemEls.delete(Number(last.dataset.idx)); }
}

function selectEvent(idx){
  const e = events.find(x => x.idx === idx);
  if (!e) return;
  if (selectedIdx !== null){ const old = itemEls.get(selectedIdx); if (old) old.classList.remove('active'); }
  selectedIdx = idx;
  const el = itemEls.get(idx); if (el) el.classList.add('active');
  fillReview(e, $('evClip'), $('evEmpty'), $('evText'), $('evMeta'));
  document.querySelectorAll('#chart rect[data-idx]').forEach(r => {
    r.classList.toggle('bar-sel', Number(r.dataset.idx) === idx);
  });
}

function renderStats(){
  const total = events.length;
  let resp = 0, sum = 0;
  for (const e of events){ if (e.gate === 'response') resp++; sum += Number(e.p) || 0; }
  $('stTotal').textContent = total; $('stResp').textContent = resp; $('stSil').textContent = total - resp;
  $('stAvg').textContent = total ? (sum / total).toFixed(2) : '–';
}

function renderChart(){
  const svg = $('chart');
  const list = events.slice(-60), n = list.length;
  const W = 600, H = 110, pad = 4, top = 8, base = H - 6;
  const ty = base - THRESHOLD * (base - top);
  let html = '<line class="thr" x1="0" x2="' + W + '" y1="' + ty + '" y2="' + ty + '"></line>' +
    '<text class="thr-t" x="' + (W - 58) + '" y="' + Math.max(10, ty - 3) + '">阈值 ' + Number(THRESHOLD).toFixed(2) + '</text>';
  if (n){
    const bw = (W - pad * 2) / n, gap = bw > 6 ? 2 : (bw > 3 ? 1 : 0);
    for (let i = 0; i < n; i++){
      const e = list[i];
      const h = Math.max(2, Math.min(1, Number(e.p) || 0) * (base - top));
      const w = Math.max(1, bw - gap), x = pad + i * bw + gap / 2;
      const cls = (e.gate === 'response' ? 'bar-r' : 'bar-s') + (e.idx === selectedIdx ? ' bar-sel' : '');
      html += '<rect class="' + cls + '" data-idx="' + e.idx + '" x="' + x.toFixed(1) + '" y="' + (base - h).toFixed(1) +
        '" width="' + w.toFixed(1) + '" height="' + h.toFixed(1) + '"><title>#' + (e.idx + 1) + ' ' + fmtTime(e.at) +
        ' p=' + Number(e.p).toFixed(2) + '</title></rect>';
    }
  }
  svg.innerHTML = html;
  $('chartThr').textContent = '阈值 ' + Number(THRESHOLD).toFixed(2);
  $('chartHint').textContent = n ? '最近 ' + n + ' 段的门控概率（点击柱形查看该段）' : '最近 60 段的门控概率（点击柱形查看该段）';
}
$('chart').addEventListener('click', ev => {
  const t = ev.target.closest('rect[data-idx]');
  if (!t) return;
  setFollow(false); selectEvent(Number(t.dataset.idx));
});

function renderStatus(s){
  const online = s.colab.ok;
  $('pColab').textContent = online ? ('v' + (s.colab.version || '?')) : (s.remote ? '未连接' : '未设置');
  $('pColab').style.color = online ? 'var(--gold2)' : 'var(--bad)';
  $('kvColab').textContent = online ? ('已连接' + (s.colab.version ? ' · v' + s.colab.version : '')) : '未连接';
  $('kvPush').textContent = '成功 ' + s.push.pushed + (s.push.failed ? ' · 失败 ' + s.push.failed : '');
  $('kvMode').textContent = s.mode || '—';
  if (document.activeElement !== $('remote')) $('remote').value = s.remote;
  const src = $('srcChip');
  src.className = 'chip' + (s.source ? ' on' : '');
  src.textContent = s.source ? (s.source === 'screen' ? '屏幕分享' : '已接流') : '未接流';
  const seg = $('segChip');
  seg.className = 'chip' + (s.seg.alive ? ' on' : (s.errors.seg ? ' err' : ''));
  seg.textContent = s.seg.alive ? '切段中' : (s.errors.seg ? '切段失败' : '未运行');
  const chip = $('playChip'), note = $('playerError');
  let cls = 'chip', text = '未接流', msg = '', dotCls = 'dot';
  if (s.source){
    if (s.errors.mirror){ cls += ' err'; text = '拉流失败'; msg = s.errors.mirror; dotCls = 'dot err'; }
    else if (s.mirror.starting || s.mirror.alive){
      if (!s.mirror.ready){ cls += ' on'; text = '正在接流…'; }
      else if (s.mirror.stale_sec > s.stale_limit){ cls += ' warn'; text = '源已 ' + s.mirror.stale_sec + ' 秒无新画面'; }
      else { cls += ' on'; text = '直播中'; }
    } else { text = '播放结束'; dotCls = 'dot off'; }
    if (retries > 10 && attached === -1){ cls = 'chip err'; text = '播放器出错'; msg = lastFatal; dotCls = 'dot err'; }
  } else { dotCls = 'dot off'; }
  chip.className = cls; chip.textContent = text;
  $('pLive').textContent = text;
  $('liveDot').className = dotCls;
  note.textContent = msg; note.style.display = msg ? '' : 'none';
  const mode = $('modeChip'); mode.textContent = s.mode;
  mode.style.display = s.mode && s.mode !== '直接转封装' ? '' : 'none';
  // 顶部横幅与设置页远端错误
  const lost = !s.colab.ok && s.colab.error;
  const banner = $('banner'), re = $('remoteError');
  const msgTxt = lost ? ('远端连不上：' + s.colab.error + '（点这里去设置）') : '';
  banner.textContent = msgTxt; banner.classList.toggle('show', !!lost);
  re.textContent = lost ? ('远端连不上：' + s.colab.error) : ''; re.classList.toggle('show', !!lost);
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
    renderStatus(s);
    events = s.events || [];
    updateTimeline(); renderStats(); renderChart();
    if (follow && events.length){
      const latest = events[events.length - 1];
      if (selectedIdx !== latest.idx) selectEvent(latest.idx);
    } else if (selectedIdx === null && events.length){
      selectEvent(events[events.length - 1].idx);
    }
    let lastResp = null;
    for (let i = events.length - 1; i >= 0; i--) if (events[i].gate === 'response' && events[i].text){ lastResp = events[i]; break; }
    if (lastResp && lastResp.idx !== lastLiveResp){
      lastLiveResp = lastResp.idx;
      fillReview(lastResp, $('liveClip'), $('liveEmpty'), $('liveText'), $('liveMeta'));
    }
  } catch (e) {}
}

async function setSource(v){
  v = (v || '').trim();
  if (!v) return toast('请先填流地址');
  const r = await fetch('/set_source', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({source: v})});
  if (!r.ok) return toast('接流失败 ' + r.status);
  detach(); events = []; renderedMax = -1; itemEls.clear(); selectedIdx = null; lastLiveResp = -1;
  $('timeline').innerHTML = '<div class="empty">正在接流…</div>';
  fillReview(null, $('liveClip'), $('liveEmpty'), $('liveText'), $('liveMeta'));
  fillReview(null, $('evClip'), $('evEmpty'), $('evText'), $('evMeta'));
  renderStats(); renderChart();
  toast(v === 'screen' ? '开始屏幕分享' : '正在接流');
}
async function setRemote(){
  let v = $('remote').value.trim();
  while (v.endsWith('/')) v = v.slice(0, -1);
  const r = await fetch('/set_remote', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({remote: v})});
  toast(r.ok ? '远端地址已更新' : '地址不对，要以 http:// 或 https:// 开头');
}
async function loadCfg(){
  try { const c = await (await fetch('/api/config')).json();
    $('cfgSeg').value = c.segment_sec; $('cfgQ').value = c.analysis_quality || 'lite';
    $('cfgTh').value = c.gate_threshold;
    $('cfgThV').textContent = Number(c.gate_threshold).toFixed(2);
    THRESHOLD = Number(c.gate_threshold) || 0.5;
    $('cfgTok').value = c.max_new_tokens; $('cfgFr').value = c.num_frames;
    $('cfgPrompt').value = c.user_prompt || '';
    renderChart(); } catch (e) {}
}
$('cfgTh').addEventListener('input', e => {
  $('cfgThV').textContent = Number(e.target.value).toFixed(2);
  THRESHOLD = Number(e.target.value); renderChart();
});
$('url').addEventListener('keydown', e => { if (e.key === 'Enter') setSource($('url').value); });
$('remote').addEventListener('keydown', e => { if (e.key === 'Enter') setRemote(); });
async function saveCfg(){
  const body = {segment_sec: Number($('cfgSeg').value), analysis_quality: $('cfgQ').value,
    gate_threshold: Number($('cfgTh').value),
    max_new_tokens: Number($('cfgTok').value), num_frames: Number($('cfgFr').value),
    user_prompt: $('cfgPrompt').value};
  const r = await (await fetch('/api/config', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)})).json();
  THRESHOLD = Number(body.gate_threshold); renderChart(); renderStats();
  toast(r.colab_ok ? (r.seg_changed ? '切段设置已生效，其余参数已推送远端' : '已推送远端')
                   : (r.seg_changed ? '切段设置已生效；远端未连接，其余参数没送达' : '远端未连接，参数没送达'));
}
async function resetCfg(){
  await fetch('/api/config', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(DEFAULTS)});
  loadCfg(); toast('已恢复默认');
}
try { const t = localStorage.getItem('mageTab'); if (t) showTab(t); } catch (e) {}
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

    def _serve_media(self, path, ctype):
        """支持 Range 的媒体文件服务（浏览器回放片段/拖动进度需要）。"""
        try:
            size = os.path.getsize(path)
        except OSError:
            return self._send(404, '{"error":"not ready"}', 'application/json')
        start, end, code = 0, size - 1, 200
        rng = self.headers.get('Range', '')
        if rng.startswith('bytes='):
            a, _, b = rng[6:].partition('-')
            try:
                if a:
                    start = int(a)
                if b:
                    end = min(int(b), size - 1)
                code = 206
            except ValueError:
                start, end, code = 0, size - 1, 200
        length = max(0, end - start + 1)
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-store')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(length))
        self.end_headers()
        try:
            with open(path, 'rb') as f:
                f.seek(start)
                self.wfile.write(f.read(length))
        except OSError:
            pass

    def _serve_thumb(self, name):
        """解说片段缩略图：第一次请求时用 ffmpeg 从本地切段里抽一帧并缓存。"""
        if not name.endswith('.jpg') or os.path.basename(name) != name:
            return self._send(404, '{"error":"not found"}', 'application/json')
        thumb = os.path.join(THUMB_DIR, name)
        if not os.path.exists(thumb):
            seg = os.path.splitext(name)[0] + '.mp4'
            src = os.path.join(SEG_DIR, seg)
            if os.path.basename(seg) != seg or not os.path.exists(src):
                return self._send(404, '{"error":"not found"}', 'application/json')
            os.makedirs(THUMB_DIR, exist_ok=True)
            ok = False
            for ss in ('1', '0'):
                r = subprocess.run(
                    ['ffmpeg', '-y', '-loglevel', 'error', '-ss', ss, '-i', src, '-frames:v', '1',
                     '-vf', 'scale=320:-2', thumb], capture_output=True)
                if r.returncode == 0 and os.path.exists(thumb) and os.path.getsize(thumb) > 0:
                    ok = True
                    break
            if not ok:
                return self._send(404, '{"error":"thumb failed"}', 'application/json')
        self._serve(thumb, 'image/jpeg')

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
        elif route.startswith('/clips/'):
            name = os.path.basename(urllib.parse.unquote(route))
            if name.startswith('seg_') and name.endswith('.mp4'):
                self._serve_media(os.path.join(SEG_DIR, name), 'video/mp4')
            else:
                self._send(404, '{"error":"not found"}', 'application/json')
        elif route.startswith('/thumbs/'):
            self._serve_thumb(os.path.basename(urllib.parse.unquote(route)))
        elif route == '/api/state':
            with LOCK:
                out = {k: v for k, v in STATE.items() if not k.startswith('_')}
                mapping = dict(STATE['_mapping'])
                evs = []
                for e in STATE['events']:
                    e2 = dict(e)
                    m = mapping.get(e2.get('seg') or '')
                    if m:
                        local = m.get('local', '')
                        e2['clip'] = local
                        e2['thumb'] = (os.path.splitext(local)[0] + '.jpg') if local else ''
                        if not e2.get('at'):
                            e2['at'] = m.get('at')
                    evs.append(e2)
                out['events'] = evs
                self._send(200, json.dumps(out, ensure_ascii=False), 'application/json; charset=utf-8')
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
    os.makedirs(THUMB_DIR, exist_ok=True)
    load_mapping()
    prune_old_segments()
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
