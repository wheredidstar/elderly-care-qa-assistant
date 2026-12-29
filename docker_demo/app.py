# -*- coding: utf-8 -*-
import json
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass
class 样本:
    文本: str
    标签: int


样本列表 = [
    样本("这个功能挺好用", 1),
    样本("物流太慢了", 0),
    样本("包装完好，发货也快", 1),
]


def 批次(样本列表: list[样本]) -> int:
    return len(样本列表)


def 渲染页面() -> str:
    条目 = "\n".join(
        f"    <li>{条.文本}（标签：{条.标签}）</li>" for 条 in 样本列表
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>样本标注小工具</title>
</head>
<body>
  <h1>样本标注小工具</h1>
  <p>当前共 {批次(样本列表)} 条样本。</p>
  <ul>
{条目}
  </ul>
  <p>接口：<a href="/api/samples">/api/samples</a> ｜ <a href="/health">/health</a></p>
</body>
</html>
"""


class 处理器(BaseHTTPRequestHandler):
    def 回复(self, 状态码: int, 内容类型: str, 正文: bytes):
        self.send_response(状态码)
        self.send_header("Content-Type", 内容类型)
        self.send_header("Content-Length", str(len(正文)))
        self.end_headers()
        self.wfile.write(正文)

    def do_GET(self):
        if self.path == "/":
            self.回复(200, "text/html; charset=utf-8", 渲染页面().encode("utf-8"))
        elif self.path == "/api/samples":
            数据 = json.dumps(
                [asdict(条) for 条 in 样本列表], ensure_ascii=False
            ).encode("utf-8")
            self.回复(200, "application/json; charset=utf-8", 数据)
        elif self.path == "/health":
            self.回复(200, "text/plain; charset=utf-8", b"ok")
        else:
            self.回复(404, "text/plain; charset=utf-8", b"not found")

    def log_message(self, 格式, *参数):
        print(f"{self.address_string()} - {格式 % 参数}", flush=True)


def main():
    服务 = ThreadingHTTPServer(("0.0.0.0", 8000), 处理器)
    print("样本标注小工具已启动: http://0.0.0.0:8000", flush=True)
    print(f"监听 8000 端口，共 {批次(样本列表)} 条样本", flush=True)
    服务.serve_forever()


if __name__ == "__main__":
    main()
