# misloop.askender.xyz 部署说明

## 现状

| 项 | 值 |
|---|---|
| 站点 | **https://misloop.askender.xyz/** |
| Pages 项目 | `misloop`（production branch `main`） |
| Pages 直连 | https://misloop.pages.dev/ |
| 本次部署 | `acd55090`（https://acd55090.misloop.pages.dev） |
| 时间 | 2026-12-18 |
| 源文件 | `docs/意识迷途-可玩版.html`（离线单文件，权重内嵌；构建后拆分成小文件） |
| 发布构建 | `python3 build_site.py` → `dist-misloop/`（index.html 68 KB + 两个带哈希的权重 bin） |
| 线上体积 | index.html 21.9 KB（gzip）+ AZ 权重 82 KB + v9 权重 93 KB（后两者按需加载、immutable 缓存） |
| 边缘缓存 | Page Rule `misloop.askender.xyz/*`：Cache Everything（HTML 命中后 TTFB 明显下降） |
| 域名 | `askender.xyz` 在 Cloudflare；CNAME `misloop` → `misloop.pages.dev`（proxied） |

命名：**misloop** = 迷（mis-）+ 循环（loop），对应"意识迷途"与游戏的核心机制（固定循环/长循环）。

## 重新发布

```bash
cd ~/dreamgame
python3 build_site.py            # 拆出 az-<hash>.bin / v9-<hash>.bin，index.html 只剩 68 KB
set -a; . ~/.config/cloudflare/pages.env; set +a
npx --yes wrangler@latest pages deploy dist-misloop --project-name=misloop --branch=main --commit-dirty=true
# 部署后必须清边缘缓存（Page Rule 是 Cache Everything，不清会最多 4 小时看到旧版）
ZONE_ID=$(curl -sS "https://api.cloudflare.com/client/v4/zones?name=askender.xyz" \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" | python3 -c 'import sys,json;print(json.load(sys.stdin)["result"][0]["id"])')
curl -sS -X POST "https://api.cloudflare.com/client/v4/zones/$ZONE_ID/purge_cache" \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" -H 'Content-Type: application/json' \
  --data '{"files":["https://misloop.askender.xyz/"]}'
```

看到 `Deployment complete` 再算成功；随后 `curl -sS --compressed -o /dev/null -w '%{http_code}\n' https://misloop.askender.xyz/` 应为 200。

## 回滚

Cloudflare Dashboard → Workers & Pages → `misloop` → Deployments → 选上一个部署 → Rollback。
或用旧版本文件重新 `wrangler pages deploy`（Pages 会保留历史部署）。

## 注意

- `~/.config/cloudflare/pages.env` 只有 `CLOUDFLARE_API_TOKEN`，没有 Account ID；
  API 调用时从 `GET /zones?name=askender.xyz` 的 `result[0].account.id` 取。
- 权重已拆成外部文件：AZ 用 int8（82 KB，策略 argmax 与 f32 一致率 99.5%，价值 MAE 0.02），
  v9 保持 f32（93 KB）。两者都只在选中对应 AI 时才 fetch，文件名带内容哈希、缓存一年。
- Page Rule 是 `Cache Everything`，改版后要 **purge**，否则边缘最多 4 小时旧版。
- 域名绑定状态：`GET /accounts/<acct>/pages/projects/misloop/domains/misloop.askender.xyz` → `active`。
