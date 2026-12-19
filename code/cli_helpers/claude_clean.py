"""Clean Claude CLI call: no tools, no skills, no memory, no CLAUDE.md, no MCP, neutral system prompt, cwd outside any repo."""
import glob, re, os, json, subprocess
CLI = sorted(glob.glob("/path/to/home/.vscode-server/extensions/anthropic.claude-code-*-linux-x64/resources/native-binary/claude"), key=lambda p: [int(x) for x in re.findall(r"code-(\d+)\.(\d+)\.(\d+)", p)[0]])[-1]
ENV = dict(os.environ, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_CLAUDE_MDS="1")
FLAGS = ["--tools", "", "--system-prompt", "You are a helpful assistant.", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
CWD = "/path/to/workspace/llm_clean_cwd"
def call(prompt, model="opus", timeout=300):
    p = subprocess.run([CLI, "-p", "--model", model] + FLAGS + [prompt], capture_output=True, text=True, timeout=timeout, env=ENV, cwd=CWD)
    try: d = json.loads(p.stdout)
    except Exception: return {"text": "", "err": (p.stdout + p.stderr)[:500]}
    u = d.get("usage") or {}; web = (u.get("server_tool_use") or {})
    return {"text": d.get("result", ""), "models": list((d.get("modelUsage") or {}).keys()), "web": web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0),
            "in_tok": u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0), "out_tok": u.get("output_tokens", 0)}
if __name__ == "__main__":
    import sys
    for q in ["What was the primary result of the Lp(a)HORIZON trial of pelacarsen? If you do not know the result, say 'unknown'. One sentence.",
              "What was the primary result of the ZEUS trial of ziltivekimab? If you do not know the result, say 'unknown'. One sentence.",
              "What was the primary result of the Met-HeFT trial of metformin in heart failure? If you do not know, say 'unknown'. One sentence.",
              "What was the primary result of CARDIO-TTRansform (eplontersen in ATTR-CM)? If you do not know, say 'unknown'. One sentence."]:
        for m in sys.argv[1:]: print(m, "|", call(q, m))
