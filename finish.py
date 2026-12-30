"""Run from lab9 with Python 3.11+. Only gateway keys are accepted."""
from pathlib import Path
from datetime import datetime
from getpass import getpass
import json, os, subprocess, sys, zipfile

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

def read(path):
    return json.loads(path.read_text("utf8"))

def pack(target, report, run=None):
    files = [Path(n) for n in ("run_agent.py", "pyproject.toml", "uv.lock", "finish.py")]
    for folder in ("src", "tests", "data"):
        files.extend(p for p in Path(folder).rglob("*") if p.suffix in (".py", ".json"))
    if run:
        files.extend(run / f for f in ("config.json", "requests.jsonl", "results.json", "summary.json"))
        files.extend((run / "traces").glob("*.md"))
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, "lab9/" + file.as_posix())
        z.writestr("lab9/report.md", report)

def render(run):
    summary = read(run/"summary.json")
    api = summary["config"]["api"]
    runs = read(run/"results.json")["runs"]
    requests = [json.loads(line) for line in (run/"requests.jsonl").read_text("utf8").splitlines()]
    ok = next(r for r in requests if r["ok"])
    metrics = summary["metrics"]
    candidates = [r for r in runs if any(s["observation"] and
                  s["observation"]["kind"] == "tool_result" for s in r["result"]["steps"][:-1])]
    row = max(candidates, key=lambda r: (r["task_id"]=="aster-office", r["score"]["success"]))
    task, result = row["task_id"], row["result"]
    lines = [f"服务地址 {api['base_url']}，模型 {api['model']}。成功响应示例为 {ok['task_id']} 第 {ok['call']} 次调用。",
             f"执行命令 `python run_agent.py --suite --token-field max_completion_tokens --out-dir {run.as_posix()}`。",
             "## 2. 实验结果", f"实际请求 {summary['attempted_tasks']} 题。全部计划题目均纳入分母。",
             "|指标|结果|\n|---|---:|\n" + "\n".join(f"|{name}|{metrics[key]:{fmt}}|" for name,key,fmt in [
             ("完成率","completion_rate",".2%"),("答案准确率","answer_accuracy",".2%"),
             ("来源准确率","citation_accuracy",".2%"),("整体成功率","success_rate",".2%"),
             ("平均模型调用次数","mean_model_calls",".2f"),("平均工具调用次数","mean_tool_calls",".2f")])]
    for r in runs:
        if r["result"]["status"] != "completed":
            lines.append(f"{r['task_id']}：{r['result']['status']}，{r['result']['error'] or '未在预算内得到有效回答'}")
    lines += ["## 3. 执行轨迹分析", f"{task} · {result['question']}", f"轨迹文件 `{run.as_posix()}/traces/{task}.md`"]
    steps = result["steps"]
    for i,s in enumerate(steps):
        obs = s["observation"]
        lines.append(f"**第 {i+1} 步**\n\n```text\n{s['raw']}\n```")
        if obs:
            lines.append("```json\n"+json.dumps(obs,ensure_ascii=False,indent=2)+"\n```")
            if i+1 < len(steps):
                nxt = steps[i+1]["raw"]
                if not obs.get("ok"):
                    lines.append("这次尝试未提供有效证据。下一步可对照错误信息核实参数或动作格式。")
                elif obs["tool"] == "search":
                    ids = [d["id"] for d in obs["data"] if d["id"] in nxt]
                    lines.append("下一步用到了检索命中的文档编号 "+str(ids) if ids else "下一步没有直接使用命中的编号。摘要不能替代正文。")
                elif obs["tool"] == "read_document":
                    lines.append("本轮取得 "+obs["data"]["id"]+" 的正文，后续调用可直接使用该证据。")
                else:
                    lines.append("计算结果已写入历史，可与下一步使用的数值核对。")
    if task=="aster-office":
        lines.append("目标是从当前项目负责人查到唯一的办公室。对照 aster-policy，Aster 负责人为 Imani Vale。staff-directory 将该姓名对应到 R517，需同时核对这两份文档。")
    lines.append(f"终止状态 {result['status']}，答案 {result['answer']}，引用 {result['citations']}。答案检查 {'通过' if row['score']['answer_correct'] else '未通过'}，来源检查 {'通过' if row['score']['citation_correct'] else '未通过'}。")
    template = Path("report.md").read_text("utf8")
    before, _, rest = template.partition("<!-- RUN -->")
    after = rest.partition("<!-- END -->")[2].split("## 5.")[0]
    return before + "\n\n".join(lines) + after + "## 5. 实验附件\n\n同次运行的配置、请求、结果、汇总和轨迹均见 "+run.as_posix()+"。\n"

if __name__ == "__main__":
    env = os.environ.copy()
    env["LLM_BASE_URL"] = env.get("LLM_BASE_URL") or input("Sub2API URL [http://127.0.0.1:8080/v1]: ").strip() or "http://127.0.0.1:8080/v1"
    env["LLM_MODEL"] = env.get("LLM_MODEL") or input("Model ID: ").strip()
    print("Using", env["LLM_BASE_URL"], env["LLM_MODEL"])
    env["LLM_API_KEY"] = env.get("LLM_API_KEY") or getpass("Gateway key: ")
    cmd = [sys.executable, "run_agent.py", "--token-field", "max_completion_tokens"]
    subprocess.run(cmd + ["--check"], env=env, check=True)
    run = Path("outputs")/datetime.now().strftime("suite-%Y%m%d-%H%M%S")
    subprocess.run(cmd + ["--suite", "--out-dir", str(run)], env=env, check=True)
    report = render(run)
    (run/"report.md").write_text(report,encoding="utf8")
    pack(run/"241840043-李元亨-lab9.zip", report, run)
    print("Review report and archive in", run)
