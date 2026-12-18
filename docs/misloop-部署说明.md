# misloop.askender.xyz 部署说明

## 现状

| 项 | 值 |
|---|---|
| 站点 | **https://misloop.askender.xyz/** |
| Pages 项目 | `misloop`（production branch `main`） |
| Pages 直连 | https://misloop.pages.dev/ |
| 本次部署 | `acd55090`（https://acd55090.misloop.pages.dev） |
| 时间 | 2026-12-18 |
| 源文件 | `docs/意识迷途-可玩版.html`（单文件，613 KB，权重内嵌，无外部请求） |
| 域名 | `askender.xyz` 在 Cloudflare；CNAME `misloop` → `misloop.pages.dev`（proxied） |

命名：**misloop** = 迷（mis-）+ 循环（loop），对应"意识迷途"与游戏的核心机制（固定循环/长循环）。

## 重新发布

```bash
cd ~/dreamgame
rm -rf dist-misloop && mkdir -p dist-misloop
cp docs/意识迷途-可玩版.html dist-misloop/index.html
set -a; . ~/.config/cloudflare/pages.env; set +a
npx --yes wrangler@latest pages deploy dist-misloop --project-name=misloop --branch=main --commit-dirty=true
```

看到 `Deployment complete` 再算成功；随后 `curl -sS --compressed -o /dev/null -w '%{http_code}\n' https://misloop.askender.xyz/` 应为 200。

## 回滚

Cloudflare Dashboard → Workers & Pages → `misloop` → Deployments → 选上一个部署 → Rollback。
或用旧版本文件重新 `wrangler pages deploy`（Pages 会保留历史部署）。

## 注意

- `~/.config/cloudflare/pages.env` 只有 `CLOUDFLARE_API_TOKEN`，没有 Account ID；
  API 调用时从 `GET /zones?name=askender.xyz` 的 `result[0].account.id` 取。
- 页面 613 KB（内嵌 v9 + AZ 权重），用 `curl` 验证时加 `--compressed`，否则 613 KB 明文下载会很慢。
- 域名绑定状态：`GET /accounts/<acct>/pages/projects/misloop/domains/misloop.askender.xyz` → `active`。
