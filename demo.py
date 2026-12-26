"""WenhuoLM 对话框 demo —— 用预训练好的小模型接话。

运行（默认在浏览器里打开一个对话窗口）:

    python3 demo.py

对局底部输入一句话，回车，模型就会在上面逐字接话。
页面顶部可以调 温度 / top-k / 生成长度。
（只用 Python 标准库，不依赖任何三方包。）

其它用法:

    python3 demo.py --prompt "《水调歌头》"   # 命令行直接生成一次
    python3 demo.py --terminal              # 命令行交互模式
    python3 demo.py --no-browser --port 8765
    python3 demo.py --ckpt checkpoints/ckpt.npz
"""
import argparse
import json
import http.server
import sys
import threading
import webbrowser

import numpy as np

from wenhoulm.model import softmax
from wenhoulm.train import load_checkpoint


# ---------------------------------------------------------------------------
# 生成核心
# ---------------------------------------------------------------------------

def char_generator(model, tokenizer, prompt, max_new_tokens, temperature, top_k,
                   seed=0):
    """按字逐个生成，yield 出每个新字符。prompt 为空时从「《」开始。"""
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt) if prompt else [tokenizer.stoi["《"]]
    for _ in range(max_new_tokens):
        ctx = np.array([ids[-model.cfg.block_size:]], dtype=np.int64)
        logits, _ = model.forward(ctx)
        last = logits[0, -1] / max(temperature, 1e-8)
        if top_k:
            k = min(top_k, len(last))
            kth = np.partition(last, -k)[-k]
            last = np.where(last < kth, -np.inf, last)
        probs = softmax(last)
        nxt = int(rng.choice(len(probs), p=probs))
        ids.append(nxt)
        yield tokenizer.itos[nxt]


def topk_probs(model, ids, k=5, temperature=1.0):
    """给定上下文 ids，返回模型对下一个字的 top-k 预测 (idx, prob)。"""
    ctx = np.array([ids[-model.cfg.block_size:]], dtype=np.int64)
    logits, _ = model.forward(ctx)
    last = logits[0, -1] / max(temperature, 1e-8)
    probs = softmax(last)
    order = np.argsort(probs)[::-1][:k]
    return [(int(order[i]), float(probs[order[i]])) for i in range(len(order))]


def vis(ch):
    """让空格、换行等不可见字符在终端里也能显示出来。"""
    return {"\n": "\\n", "\t": "\\t", " ": "␣"}.get(ch, ch)


# ---------------------------------------------------------------------------
# 浏览器对话框（纯标准库 http.server）
# ---------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WenhuoLM · 文火慢训</title>
<style>
  :root { --bg:#f6f1e7; --paper:#fffdf8; --ink:#2b2a27; --muted:#8a8377;
          --accent:#b3541e; --line:#e5dcca; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body { background: var(--bg); color: var(--ink);
         font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei",
                      system-ui, sans-serif; display: flex; justify-content: center; }
  .dialog { width: 100%; max-width: 820px; height: 100%; max-height: 100vh;
            display: flex; flex-direction: column; padding: 14px 16px 16px; gap: 10px; }
  header { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 21px; letter-spacing: 1px; font-weight: 650; }
  header h1 span { color: var(--accent); }
  header .sub { color: var(--muted); font-size: 12px; }
  .params { display: flex; gap: 14px; flex-wrap: wrap; align-items: center;
            font-size: 12.5px; color: var(--muted); }
  .params label { display: inline-flex; align-items: center; gap: 5px; }
  .params input { width: 58px; padding: 3px 6px; border: 1px solid var(--line);
                  border-radius: 6px; background: var(--paper); color: var(--ink);
                  font-size: 12.5px; text-align: center; }
  #log { flex: 1; overflow-y: auto; background: var(--paper);
         border: 1px solid var(--line); border-radius: 14px; padding: 16px;
         display: flex; flex-direction: column; gap: 12px;
         box-shadow: 0 2px 10px rgba(90,70,40,.06); }
  .row { display: flex; gap: 10px; align-items: flex-start; }
  .row.user { flex-direction: row-reverse; }
  .who { flex: 0 0 auto; width: 42px; height: 42px; border-radius: 50%;
         display: grid; place-items: center; font-size: 12px; font-weight: 600;
         background: #efe4d2; color: #7a5b34; user-select: none; }
  .row.user .who { background: var(--accent); color: #fff; }
  .bubble { max-width: 78%; padding: 9px 13px; border-radius: 14px;
            background: #f1e9da; white-space: pre-wrap; word-break: break-word;
            font-size: 16px; line-height: 1.75; }
  .row.user .bubble { background: var(--accent); color: #fff; }
  .bubble.typing::after { content: "▍"; color: var(--accent);
                          animation: blink 1s steps(2) infinite; }
  @keyframes blink { 50% { opacity: 0; } }
  .composer { display: flex; gap: 8px; }
  #input { flex: 1; padding: 12px 14px; font-size: 16px; border-radius: 12px;
           border: 1px solid var(--line); background: var(--paper); color: var(--ink);
           outline: none; font-family: inherit; }
  #input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(179,84,30,.12); }
  button { padding: 0 20px; font-size: 15px; border-radius: 12px; border: none;
           background: var(--accent); color: #fff; cursor: pointer; font-weight: 600; }
  button:disabled { opacity: .5; cursor: default; }
  .hint { font-size: 12px; color: var(--muted); text-align: center; }
  .error { color: #a33; }
</style>
</head>
<body>
<div class="dialog">
  <header>
    <h1>WenhuoLM <span>文火</span></h1>
    <span class="sub" id="meta">加载模型中…</span>
  </header>
  <div class="params">
    <label>温度 <input id="temp" type="number" step="0.1" min="0.1" value="0.8"></label>
    <label>top-k <input id="topk" type="number" step="1" min="0" value="20"></label>
    <label>生成长度 <input id="steps" type="number" step="10" min="1" value="120"></label>
  </div>
  <div id="log"></div>
  <div class="composer">
    <input id="input" autocomplete="off" placeholder="输入一句开头，回车让模型接话…">
    <button id="send">发送</button>
  </div>
  <div class="hint">字符级小模型，擅长宋词风格的续写 · Enter 发送</div>
</div>
<script>
const log = document.getElementById('log');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');

function addMsg(who, cls, text) {
  const row = document.createElement('div');
  row.className = 'row ' + cls;
  const avatar = document.createElement('div');
  avatar.className = 'who';
  avatar.textContent = cls === 'user' ? '你' : '文';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  row.appendChild(avatar); row.appendChild(bubble);
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
  return bubble;
}

fetch('/api/info').then(r => r.json()).then(d => {
  document.getElementById('meta').textContent =
    d.params.toLocaleString() + ' 参数 · step ' + d.step +
    ' · val_loss ' + d.val_loss.toFixed(3) + ' · 词表 ' + d.vocab;
}).catch(() => { document.getElementById('meta').textContent = ''; });

let busy = false;
async function send() {
  if (busy) return;
  const prompt = input.value.trim();
  if (!prompt) return;
  const temp = parseFloat(document.getElementById('temp').value);
  const topk = parseInt(document.getElementById('topk').value);
  const steps = parseInt(document.getElementById('steps').value);
  if (!isFinite(temp) || !isFinite(topk) || !isFinite(steps) || steps <= 0) return;

  input.value = '';
  addMsg('user', 'user', prompt);
  const bubble = addMsg('bot', 'bot', '');
  bubble.classList.add('typing');
  busy = true; sendBtn.disabled = true; input.disabled = true;

  try {
    const resp = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt, temperature: temp, top_k: topk, steps})
    });
    if (!resp.ok) {
      const err = await resp.text();
      bubble.classList.add('error');
      bubble.textContent = err || '出错了';
      return;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let text = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      text += decoder.decode(value, {stream: true});
      bubble.textContent = text;
      log.scrollTop = log.scrollHeight;
    }
    text += decoder.decode();
    bubble.textContent = text || '（没有生成内容）';
  } catch (e) {
    bubble.classList.add('error');
    bubble.textContent = '请求失败：' + e;
  } finally {
    bubble.classList.remove('typing');
    busy = false; sendBtn.disabled = false; input.disabled = false;
    input.focus();
  }
}
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
sendBtn.addEventListener('click', send);
input.focus();
</script>
</body>
</html>
"""


def run_web(model, tokenizer, meta, args):
    model_ref = {"model": model, "tokenizer": tokenizer, "meta": meta}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="text/plain; charset=utf-8"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                cfg = model_ref["model"].cfg
                self._send(200, json.dumps({
                    "params": model_ref["model"].param_count(),
                    "vocab": tokenizer.vocab_size,
                    "d_model": cfg.d_model, "n_layers": cfg.n_layers,
                    "step": meta["step"], "val_loss": meta["val_loss"],
                }), "application/json; charset=utf-8")
            else:
                self._send(404, "not found")

        def do_POST(self):
            if self.path != "/api/generate":
                self._send(404, "not found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                prompt = str(payload.get("prompt", "")).strip()
                temperature = max(float(payload.get("temperature", 0.8)), 1e-6)
                top_k = int(payload.get("top_k", 20))
                steps = max(1, min(int(payload.get("steps", 120)), 2000))
                if not prompt:
                    self._send(400, "提示词不能为空")
                    return
                try:
                    tokenizer.encode(prompt)
                except ValueError as e:
                    self._send(400, f"提示词里有词表外字符：{e}")
                    return
            except Exception as e:
                self._send(400, f"请求格式错误：{e}")
                return

            # 流式返回：每生成一个字就 flush 给浏览器
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for ch in char_generator(model_ref["model"], tokenizer, prompt,
                                         steps, temperature, top_k, seed=0):
                    data = ch.encode("utf-8")
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    port = args.port
    server = None
    for p in range(port, port + 20):
        try:
            server = Server(("127.0.0.1", p), Handler)
            port = p
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"找不到可用端口（从 {args.port} 开始试了 20 个）")

    url = f"http://127.0.0.1:{port}/"
    print(f"WenhuoLM 对话框已启动: {url}", flush=True)
    print("在浏览器里输入内容，回车即可看模型接话。按 Ctrl+C 结束。", flush=True)
    if not args.no_browser:
        threading.Thread(target=lambda: (threading.Event().wait(0.3),
                                         webbrowser.open(url)), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
        server.server_close()


# ---------------------------------------------------------------------------
# 命令行模式
# ---------------------------------------------------------------------------

def describe(model, tokenizer, meta):
    cfg = model.cfg
    print(f"checkpoint : step {meta['step']}, val_loss {meta['val_loss']:.4f}")
    print(f"模型       : {model.param_count():,} 参数 | d_model={cfg.d_model} "
          f"| layers={cfg.n_layers} | heads={cfg.n_heads} | d_ff={cfg.d_ff} "
          f"| block_size={cfg.block_size} | vocab={tokenizer.vocab_size}")


def run_one_shot(model, tokenizer, meta, args):
    describe(model, tokenizer, meta)
    prompt = args.prompt
    print(f"\n你> {prompt}")
    print("模型> ", end="", flush=True)
    for ch in char_generator(model, tokenizer, prompt, args.tokens,
                             args.temperature, args.top_k, seed=args.seed):
        print(ch, end="", flush=True)
    print()
    print("提示词处模型的 next-token top-5 预测:")
    for idx, pr in topk_probs(model, tokenizer.encode(prompt), k=5):
        print(f"  {vis(tokenizer.itos[idx])}  {pr:.4f}")


def run_terminal(model, tokenizer, meta, args):
    describe(model, tokenizer, meta)
    print("输入内容回车，模型接话。命令: /temp 0.6  /topk 20  /steps 100  /quit")
    temp, top_k, steps = args.temperature, args.top_k, args.tokens
    while True:
        try:
            line = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line.startswith("/temp"):
            temp = float(line.split()[1]); print(f"温度 = {temp}"); continue
        if line.startswith("/topk"):
            top_k = int(line.split()[1]); print(f"top_k = {top_k}"); continue
        if line.startswith("/steps"):
            steps = int(line.split()[1]); print(f"steps = {steps}"); continue
        try:
            print("模型> ", end="", flush=True)
            for ch in char_generator(model, tokenizer, line, steps, temp, top_k,
                                     seed=args.seed):
                print(ch, end="", flush=True)
            print()
        except ValueError as e:
            print(f"[错误] {e}")


def main():
    ap = argparse.ArgumentParser(description="WenhuoLM 对话框体验")
    ap.add_argument("--ckpt", default="checkpoints/ckpt.npz")
    ap.add_argument("--prompt", default=None,
                    help="给定时不开窗口，命令行直接生成一次")
    ap.add_argument("--terminal", action="store_true",
                    help="命令行交互模式（不启动网页对话框）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true",
                    help="只启动服务，不自动打开浏览器")
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, tokenizer, meta = load_checkpoint(args.ckpt)
    if args.prompt is not None:
        run_one_shot(model, tokenizer, meta, args)
    elif args.terminal:
        run_terminal(model, tokenizer, meta, args)
    else:
        run_web(model, tokenizer, meta, args)


if __name__ == "__main__":
    main()
