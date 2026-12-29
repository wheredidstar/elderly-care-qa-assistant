# 1. 指定基础镜像（从一个已有的 Python 环境开始）
FROM python:3.11-slim

# 2. 设置容器内的工作目录，之后命令都在这里执行
WORKDIR /app

# 3. 先复制依赖清单（利用缓存，见 8.7）
COPY requirements.txt .

# 4. 安装依赖
RUN pip install --no-cache-dir -r requirements.txt

# 5. 复制项目其余代码
COPY . .

# 6. 声明容器对外暴露的端口（只是说明，不真正开端口）
EXPOSE 8000

# 7. 容器启动时执行的命令
CMD ["python", "app.py"]
