# Mage-VL 流式解说 · Colab 一键部署

## 部署
打开 [MageVL_deploy.ipynb](https://colab.research.google.com/github/lalaABC/mage-vl-deploy/blob/main/MageVL_deploy.ipynb)
→ 运行时选 GPU（L4 优先）→ 全部运行 →「6. cloudflared 隧道」会打印一个 `https://….trycloudflare.com` 地址。

服务有更新时不用重新部署：在还连着的笔记本里只跑「7. 升级流式服务」那一格。

## Mac 端桥接器（本机播放 · 远端解说）

```
cd bridge
python3 mage_bridge.py --port 8093 --colab https://<隧道地址> --source <直播地址>
```

浏览器打开 http://127.0.0.1:8093 。Colab 虚拟机重启后隧道地址会变，在页面「远端地址」里填新地址点连接即可。
页面上可以换源（m3u8 / flv / rtsp，或屏幕分享），
以及这些配置：段时长、分析画质、门控阈值、生成 token、帧数、解说提示词。段时长和分析画质只重启切段，不打断播放。

## 目录
- `MageVL_deploy.ipynb` 一键部署笔记本（内嵌流式服务）
- `mage_live_service.py` 远端流式服务源码（笔记本内嵌的就是它）
- `bridge/mage_bridge.py` Mac 端桥接器 + 页面
- `bridge/hls.light.min.js` 页面用的播放库（hls.js 1.5.13）
