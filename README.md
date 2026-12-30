# Lab 9 · Agent
使用 Python 3.11 或更高版本。课程说明见 [lab9.md](lab9.md)，本地测试稿见 [report.md](report.md)。

## 在服务器上运行
在仓库根目录执行以下命令。若已有 uv，可直接使用 uv run pytest 和 uv run python finish.py。

```bash
umask 077
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'pytest>=8,<10'
python -m pytest
python finish.py
```

按提示输入服务器能访问的 Chat Completions API 根地址、模型 ID 和网关密钥。根地址含版本路径，不含 /chat/completions。密钥输入时不回显。127.0.0.1 指运行脚本的服务器。网关需要单独部署并授权，仓库不包含 Windows 数据库和凭据。

finish.py 先检查接口，再运行八题正式实验。报告与压缩包位于 outputs/suite-日期-时间/。提交前请结合实际轨迹复核分析和引用。若只运行正式题集，可设置 LLM_BASE_URL、LLM_MODEL、LLM_API_KEY 后使用 python run_agent.py --suite。保留原始日志，勿提交密钥。
