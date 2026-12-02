"""Render Markdown and LaTeX formulas to standalone HTML with native MathML.

Build-only dependencies (not needed for reading the HTML):
  uv pip install --python ../.venv/Scripts/python.exe --target .build-deps \
      markdown==3.11.3 latex2mathml==3.81.1
"""
from pathlib import Path
import html
import re
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '.build-deps'))
import markdown
from latex2mathml.converter import convert


def main():
    source = HERE / 'M20_MPC公式与实现说明.md'
    content = source.read_text(encoding='utf-8')
    formulas = []

    def replace_formula(match):
        expression = match.group(1).strip()
        mathml = convert(expression, display='block')
        ET.fromstring(mathml)  # ensure each equation is valid XML
        token = f'DOCUMENTFORMULAPLACEHOLDER{len(formulas):04d}'
        formulas.append((token, mathml, expression))
        return '\n\n' + token + '\n\n'

    content = re.sub(r'\$\$([\s\S]*?)\$\$', replace_formula, content)
    engine = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc'])
    body = engine.convert(content)
    for token, mathml, expression in formulas:
        equation = ('<div class="equation" aria-label="数学公式">' + mathml
                    + '<details><summary>查看 LaTeX</summary><pre>'
                    + html.escape(expression) + '</pre></details></div>')
        body = body.replace('<p>' + token + '</p>', equation)
    if 'DOCUMENTFORMULAPLACEHOLDER' in body:
        raise RuntimeError('A formula placeholder was not replaced')
    title = 'M20 站立 MPC：公式推导与实现说明'
    template = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TITLE</title>
<style>
:root{color-scheme:light;--ink:#17283b;--muted:#506176;--line:#dce4ed;--accent:#185c8a}
*{box-sizing:border-box}body{margin:0;background:#eef3f7;color:var(--ink);font-family:"Microsoft YaHei","Segoe UI",sans-serif;font-size:16px;line-height:1.85}
.layout{max-width:1400px;margin:auto;display:grid;grid-template-columns:280px minmax(0,1fr);gap:28px;padding:32px}
aside{position:sticky;top:24px;align-self:start;max-height:92vh;overflow:auto;font-size:13px;padding:20px;background:white;border-radius:12px}
aside ul{padding-left:18px}aside a{text-decoration:none}main{min-width:0;background:white;padding:40px 48px;border-radius:12px}
h1{font-size:30px;line-height:1.4;margin-top:0}h2{margin-top:2.2em;border-bottom:1px solid var(--line);padding-bottom:8px;font-size:23px}h3{font-size:18px;margin-top:1.6em}
a{color:var(--accent)}p{margin:1em 0}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td,th{border:1px solid var(--line);padding:9px 12px;text-align:left}th{background:#edf4f9}
pre{background:#f2f5f8;padding:16px;overflow-x:auto;font-size:13px;line-height:1.6;border-radius:6px}code{font-family:Consolas,monospace;overflow-wrap:anywhere}p code,td code{background:#f1f4f8;padding:2px 4px}
.equation{overflow-x:auto;padding:18px 12px;margin:20px 0;background:#fafcfe;border-left:3px solid #b7d5e9}math{font-size:1.12em}details{font-size:12px;color:var(--muted);margin-top:12px}summary{cursor:pointer}
.notice{font-size:13px;color:var(--muted);padding:12px 16px;background:#eef5fa;border-radius:6px;margin-bottom:24px}
@media(max-width:950px){.layout{display:block;padding:12px}aside{position:static;max-height:280px;margin-bottom:16px}main{padding:24px 18px}h1{font-size:26px}}
@media print{body{background:white;font-size:10pt}.layout{display:block;padding:0}aside,.notice,details{display:none}main{padding:0}h2,h3{break-after:avoid}.equation,pre,tr{break-inside:avoid}a{color:inherit;text-decoration:none}math{font-size:1em}@page{size:A4;margin:18mm}}
</style></head><body><div class="layout">
<aside><strong>阅读目录</strong>TOC</aside><main>
<div class="notice">离线文档 · 公式使用浏览器原生 MathML，无需联网。建议用新版 Edge / Chrome / Firefox 打开；可按 Ctrl+P 保存为 PDF。每个公式下可展开查看 LaTeX。</div>
BODY</main></div></body></html>'''
    result = template.replace('TITLE', html.escape(title)).replace('TOC', engine.toc).replace('BODY', body)
    target = source.with_suffix('.html')
    target.write_text(result, encoding='utf-8')
    print(f'{target.name}: {len(formulas)} formulas, {len(result.encode("utf-8"))} bytes')


if __name__ == '__main__':
    main()
