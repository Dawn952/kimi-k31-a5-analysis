import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const read=name=>fs.readFileSync(path.join(root,'src',name),'utf8');
const css=['style.css','localtp.css'].map(read).join('\n');
const profile=JSON.parse(fs.readFileSync(path.join(root,'data/localtp-profile-20261113.json'),'utf8'));
const js=('window.KimiA5LocalTPProfileData='+JSON.stringify(profile)+';\n'+['diagram-layout.js','localtp-design.js','localtp-profile.js','shell.js','localtp-view.js'].map(read).join('\n;\n')).replaceAll('</script','<\\/script');
const html=`<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Kimi K3.1 A5 纯DP/localTP：显存权重、计算通信依赖、EP64 多流调度与 EP32 设备采样对照。"><title>Kimi K3.1 · A5 localTP 分析</title>
<style>${css}
body[data-page=localtp]{background:#0b141c}.public-wrap{max-width:1460px;margin:auto;padding:22px}body[data-page=localtp] main{padding:0;max-width:none}.public-nav{display:flex;align-items:center;gap:22px;flex-wrap:wrap;max-width:1856px;margin:0 auto 22px;padding-bottom:14px;border-bottom:1px solid #304957;font-size:12px}.public-nav b{margin-right:auto;color:#bddfe3}.public-evidence{margin:24px 0}.public-evidence p{font-size:12px;line-height:1.9;color:#a9c0cd}.public-evidence code{overflow-wrap:anywhere}@media(max-width:700px){.public-wrap{padding:14px}.public-nav{gap:12px}}
</style></head><body data-page="localtp"><div class="public-wrap"><nav class="public-nav"><b>INFERENCE ATLAS　/　KIMI K3.1</b><a href="#lp-flow">依赖图</a><a href="#lp-cost">权重与通信</a><a href="#lp-config">部署条件</a><a href="memory.html">1M 显存计算器</a><a href="https://github.com/Dawn952/kimi-k31-a5-analysis/blob/main/design/README.md">设计文档 ↗</a></nav><main id="main"><div id="view"></div></main>
</div><script>${js}\nrenderLocalTP();</script></body></html>`;
const outputHtml=html;
fs.writeFileSync(path.join(root,'docs/index.html'),outputHtml);
fs.writeFileSync(path.join(root,'docs/images/shared-localtp-current-20261117.svg'),
  (await import('node:module')).createRequire(import.meta.url)('../src/shared-tp-current.js').svg);
console.log('Built self-contained docs/index.html: '+Buffer.byteLength(outputHtml)+' bytes');
await import('./build-memory.mjs');
await import('./export-profile-diagrams.mjs');
